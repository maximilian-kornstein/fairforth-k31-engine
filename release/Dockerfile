# Build with the extracted Linux binary archive as context. No weights included.
FROM debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/opt/fairforth/bin:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
WORKDIR /opt/fairforth
COPY --chmod=755 run.sh ./
COPY release/parts.txt release/parts.txt
COPY licenses/ licenses/
COPY bin/ bin/
USER 65534:65534
EXPOSE 8080
ENTRYPOINT ["/opt/fairforth/run.sh"]
CMD ["/weights", "--host", "0.0.0.0"]
