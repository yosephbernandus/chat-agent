#!/bin/bash
set -e

echo "=== Building backend image ==="
docker build -t localhost:32000/chat-agent-backend:latest ./backend

echo "=== Building frontend image ==="
docker build -t localhost:32000/chat-agent-frontend:latest ./frontend

echo "=== Pushing images to local registry ==="
docker push localhost:32000/chat-agent-backend:latest
docker push localhost:32000/chat-agent-frontend:latest

echo "=== Applying k8s manifests ==="
microk8s kubectl apply -f k8s/chat-agent-k8s.yaml

echo "=== Restarting deployments ==="
microk8s kubectl rollout restart deployment chat-agent-backend
microk8s kubectl rollout restart deployment chat-agent-frontend

echo "=== Done ==="
microk8s kubectl get pods -l 'app in (chat-agent-backend, chat-agent-frontend)'
