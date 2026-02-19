# Stage 1: Build the Rust binary
FROM debian:trixie-slim AS builder

RUN apt-get update && apt-get install -y \
    pkg-config libssl-dev cmake g++ make git libclang-dev clang curl \
    && rm -rf /var/lib/apt/lists/*

# Install Rust 1.88
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.88.0
ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /app
COPY Cargo.toml Cargo.lock* ./
COPY src/ src/

RUN cargo build --release

# Stage 2: Runtime
FROM debian:trixie-slim

RUN apt-get update && apt-get install -y \
    ca-certificates libssl3 curl \
    && rm -rf /var/lib/apt/lists/*

# Download all-MiniLM-L6-v2 ONNX model + tokenizer at build time
RUN mkdir -p /app/models && \
    curl -L -o /app/models/model.onnx \
    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx" && \
    curl -L -o /app/models/tokenizer.json \
    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/tokenizer.json"

COPY --from=builder /app/target/release/embeddings-server /usr/local/bin/embeddings-server

WORKDIR /app
ENV RUST_LOG=info
ENV MODEL_PATH=/app/models
ENV PORT=9001

EXPOSE 9001

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD curl -f http://localhost:9001/health || exit 1

CMD ["embeddings-server"]
