# Минимальное «решение», которое проходит проверку формата: отвечает наугад.
# Сборка для Pi 5:  docker buildx build --platform linux/arm64 -t chatty-cv-solution:latest --load .
FROM python:3.12-alpine
COPY run /solution/run
RUN chmod +x /solution/run
