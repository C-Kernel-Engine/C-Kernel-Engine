FROM scratch
COPY root/ /
ENV LD_LIBRARY_PATH=/runtime:/bundle
USER 65532:65532
ENTRYPOINT ["/ck-host-v8"]
CMD ["--server", "/bundle", "--port", "8080"]
