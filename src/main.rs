use actix_cors::Cors;
use actix_governor::{Governor, GovernorConfigBuilder};
use actix_web::{middleware::Logger, web, App, HttpResponse, HttpServer};
use ndarray::{Array2, ArrayViewD, Axis};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;

const MODEL_NAME: &str = "all-MiniLM-L6-v2";
const DIMENSIONS: usize = 384;

struct AppState {
    session: Mutex<ort::session::Session>,
    tokenizer: Tokenizer,
}

// --- Request / Response types ---

#[derive(Deserialize)]
struct EmbedRequest {
    text: String,
}

#[derive(Deserialize)]
struct EmbedBatchRequest {
    texts: Vec<String>,
}

#[derive(Serialize)]
struct EmbedResponse {
    embedding: Vec<f32>,
    model: &'static str,
    dimensions: usize,
}

#[derive(Serialize)]
struct EmbedBatchResponse {
    embeddings: Vec<Vec<f32>>,
    model: &'static str,
    dimensions: usize,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    service: &'static str,
    model: &'static str,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

// --- Inference helpers ---

fn embed_texts(state: &AppState, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
    let encodings = state
        .tokenizer
        .encode_batch(texts.to_vec(), true)
        .map_err(|e| format!("Tokenization failed: {}", e))?;

    let batch_size = encodings.len();
    let max_len = encodings.iter().map(|e| e.get_ids().len()).max().unwrap_or(0);

    // Build padded input tensors
    let mut input_ids = Array2::<i64>::zeros((batch_size, max_len));
    let mut attention_mask = Array2::<i64>::zeros((batch_size, max_len));
    let mut token_type_ids = Array2::<i64>::zeros((batch_size, max_len));

    for (i, encoding) in encodings.iter().enumerate() {
        for (j, &id) in encoding.get_ids().iter().enumerate() {
            input_ids[[i, j]] = id as i64;
        }
        for (j, &mask) in encoding.get_attention_mask().iter().enumerate() {
            attention_mask[[i, j]] = mask as i64;
        }
        for (j, &tid) in encoding.get_type_ids().iter().enumerate() {
            token_type_ids[[i, j]] = tid as i64;
        }
    }

    let input_ids_value = ort::value::Tensor::from_array(input_ids)
        .map_err(|e| format!("Failed to create input_ids tensor: {}", e))?;
    let attention_mask_clone = attention_mask.clone();
    let attention_mask_value = ort::value::Tensor::from_array(attention_mask)
        .map_err(|e| format!("Failed to create attention_mask tensor: {}", e))?;
    let token_type_ids_value = ort::value::Tensor::from_array(token_type_ids)
        .map_err(|e| format!("Failed to create token_type_ids tensor: {}", e))?;

    let mut session = state
        .session
        .lock()
        .map_err(|e| format!("Failed to lock session: {}", e))?;

    let outputs = session
        .run(ort::inputs![
            "input_ids" => input_ids_value,
            "attention_mask" => attention_mask_value,
            "token_type_ids" => token_type_ids_value
        ])
        .map_err(|e| format!("ONNX inference failed: {}", e))?;

    // Output shape: [batch, seq_len, hidden_dim]
    let hidden_states: ArrayViewD<'_, f32> = outputs[0]
        .try_extract_array()
        .map_err(|e| format!("Failed to extract output tensor: {}", e))?;

    let hidden_3d = hidden_states
        .into_dimensionality::<ndarray::Ix3>()
        .map_err(|e| format!("Unexpected output shape: {}", e))?;

    let mut results = Vec::with_capacity(batch_size);

    for i in 0..batch_size {
        let seq = hidden_3d.index_axis(Axis(0), i); // [seq_len, hidden_dim]
        let mask = attention_mask_clone.row(i); // [seq_len]

        // Mean pooling: average only non-padding tokens
        let mut sum = vec![0.0f32; DIMENSIONS];
        let mut count = 0.0f32;
        for (j, &m) in mask.iter().enumerate() {
            if m == 1 {
                let token_vec = seq.index_axis(Axis(0), j);
                for (k, &v) in token_vec.iter().enumerate() {
                    sum[k] += v;
                }
                count += 1.0;
            }
        }
        if count > 0.0 {
            for v in sum.iter_mut() {
                *v /= count;
            }
        }

        // L2 normalize
        let norm: f32 = sum.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in sum.iter_mut() {
                *v /= norm;
            }
        }

        results.push(sum);
    }

    Ok(results)
}

// --- Handlers ---

async fn health() -> HttpResponse {
    HttpResponse::Ok().json(HealthResponse {
        status: "ok",
        service: "embeddings-server",
        model: MODEL_NAME,
    })
}

async fn embed(state: web::Data<Arc<AppState>>, body: web::Json<EmbedRequest>) -> HttpResponse {
    let state = state.into_inner();
    let text = body.text.clone();

    let result = tokio::task::spawn_blocking(move || embed_texts(&state, &[&text])).await;

    match result {
        Ok(Ok(mut embeddings)) => HttpResponse::Ok().json(EmbedResponse {
            embedding: embeddings.remove(0),
            model: MODEL_NAME,
            dimensions: DIMENSIONS,
        }),
        Ok(Err(e)) => HttpResponse::InternalServerError().json(ErrorResponse { error: e }),
        Err(e) => HttpResponse::InternalServerError().json(ErrorResponse {
            error: format!("Task failed: {}", e),
        }),
    }
}

async fn embed_batch(
    state: web::Data<Arc<AppState>>,
    body: web::Json<EmbedBatchRequest>,
) -> HttpResponse {
    if body.texts.is_empty() {
        return HttpResponse::BadRequest().json(ErrorResponse {
            error: "texts array is empty".to_string(),
        });
    }
    if body.texts.len() > 64 {
        return HttpResponse::BadRequest().json(ErrorResponse {
            error: "Maximum 64 texts per batch".to_string(),
        });
    }

    let state = state.into_inner();
    let texts = body.texts.clone();

    let result = tokio::task::spawn_blocking(move || {
        let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
        embed_texts(&state, &refs)
    })
    .await;

    match result {
        Ok(Ok(embeddings)) => HttpResponse::Ok().json(EmbedBatchResponse {
            embeddings,
            model: MODEL_NAME,
            dimensions: DIMENSIONS,
        }),
        Ok(Err(e)) => HttpResponse::InternalServerError().json(ErrorResponse { error: e }),
        Err(e) => HttpResponse::InternalServerError().json(ErrorResponse {
            error: format!("Task failed: {}", e),
        }),
    }
}

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    dotenvy::dotenv().ok();

    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let model_path = std::env::var("MODEL_PATH").unwrap_or_else(|_| "/app/models".to_string());

    let model_file = format!("{}/model.onnx", model_path);
    let tokenizer_file = format!("{}/tokenizer.json", model_path);

    log::info!("Loading ONNX model from: {}", model_file);
    let session = ort::session::Session::builder()
        .and_then(|b| b.with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3))
        .and_then(|b| b.with_intra_threads(4))
        .and_then(|b| b.commit_from_file(&model_file))
        .expect("Failed to load ONNX model");
    log::info!("ONNX model loaded successfully");

    log::info!("Loading tokenizer from: {}", tokenizer_file);
    let mut tokenizer =
        Tokenizer::from_file(&tokenizer_file).expect("Failed to load tokenizer");
    // Enable padding so batch encoding produces uniform-length sequences
    tokenizer.with_padding(Some(tokenizers::PaddingParams::default()));
    tokenizer.with_truncation(Some(tokenizers::TruncationParams {
        max_length: 512,
        ..Default::default()
    })).expect("Failed to set truncation");
    log::info!("Tokenizer loaded successfully");

    let state = web::Data::new(Arc::new(AppState {
        session: Mutex::new(session),
        tokenizer,
    }));

    let port: u16 = std::env::var("PORT")
        .unwrap_or_else(|_| "9001".to_string())
        .parse()
        .expect("PORT must be a valid number");

    // Rate limit: 10 requests per minute per IP
    let governor_conf = GovernorConfigBuilder::default()
        .seconds_per_request(6)
        .burst_size(10)
        .finish()
        .expect("Failed to build governor config");

    log::info!("Embeddings server listening on 0.0.0.0:{}", port);

    HttpServer::new(move || {
        let cors = Cors::permissive();

        App::new()
            .app_data(state.clone())
            .wrap(Logger::default())
            .wrap(cors)
            .route("/health", web::get().to(health))
            .service(
                web::resource("/embed")
                    .wrap(Governor::new(&governor_conf))
                    .route(web::post().to(embed)),
            )
            .service(
                web::resource("/embed_batch")
                    .wrap(Governor::new(&governor_conf))
                    .route(web::post().to(embed_batch)),
            )
    })
    .bind(("0.0.0.0", port))?
    .run()
    .await
}
