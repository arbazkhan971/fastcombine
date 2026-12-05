FROM rust:1.86-slim-bookworm AS builder

WORKDIR /src
COPY Cargo.toml ./
# Cache dependencies cleanly before copying full source
RUN mkdir -p src && echo 'fn main() {}' > src/main.rs && cargo build --release && rm -rf src

COPY src ./src
RUN touch src/main.rs && cargo build --release

FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/target/release/fastcombine /usr/local/bin/fastcombine

ENV FASTCOMBINE_BIND=0.0.0.0:8090 \
    FASTCOMBINE_OUTPUT_DIR=/tmp/fastcombine \
    RUST_LOG=fastcombine=info

EXPOSE 8090

ENTRYPOINT ["fastcombine"]
CMD ["serve"]
