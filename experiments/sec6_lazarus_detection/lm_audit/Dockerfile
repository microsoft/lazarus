FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git libgomp1 libstdc++6 \
    && apt-get clean
ADD https://github.com/github/copilot-cli/releases/download/v1.0.83/copilot-linux-x64.tar.gz /tmp/copilot.tar.gz
RUN echo "ffbe1c429664b8a05efed67ecdb467123e40fcaa3c6c14ef9a98ba74da4687b7  /tmp/copilot.tar.gz" \
    | sha256sum --check - \
    && tar -xzf /tmp/copilot.tar.gz -C /usr/local/bin \
    && rm /tmp/copilot.tar.gz \
    && mkdir /workspace && chmod 1777 /workspace
WORKDIR /workspace
