> Prototype reference: deployment and runtime claims in this older design note are not verified service guarantees. See the root README for the current packaging/import limits; example metrics are not production measurements.

# Deployment Guide

## Overview

This guide provides comprehensive instructions for deploying the AI Agent Examples system across different environments, from local development to production Kubernetes clusters.

## Prerequisites

### System Requirements

**Minimum Requirements:**
- CPU: 4 cores
- RAM: 8GB
- Storage: 50GB
- Network: 1Gbps

**Recommended for Production:**
- CPU: 8+ cores
- RAM: 16GB+
- Storage: 200GB+ SSD
- Network: 10Gbps

### Software Dependencies

- Docker 20.10+
- Docker Compose 2.0+
- Kubernetes 1.25+ (for production)
- Python 3.11+
- Git

### External Services

- Redis 7.0+
- PostgreSQL 15+
- LLM Provider API Keys (OpenAI, Anthropic, etc.)

## Environment Setup

### 1. Clone Repository

```bash
git clone https://github.com/anudeepadi/agent-workflow-examples.git
cd agent-workflow-examples
```

### 2. Configure Environment

```bash
# Copy environment template
cp .env.example .env

# Edit configuration
nano .env
```

**Required Configuration:**
```bash
# API Keys
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here

# Database URLs
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/ai_agents
REDIS_URL=redis://localhost:6379

# Security
JWT_SECRET_KEY=your_secure_jwt_secret_key
API_TOKENS=your_api_token_1,your_api_token_2

# Environment
ENVIRONMENT=production
DEBUG=False
```

## Local Development

### Docker Compose Deployment

**1. Start Services:**
```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f

# Check service status
docker-compose ps
```

**2. Initialize Database:**
```bash
# Run database migrations
docker-compose exec api python -m alembic upgrade head

# Create initial data (optional)
docker-compose exec api python scripts/create_sample_data.py
```

**3. Access Services:**
- API: http://localhost:8000
- Dashboard: http://localhost:8501
- Metrics: http://localhost:9090 (Prometheus)
- Monitoring: http://localhost:3000 (Grafana)

**4. Test Installation:**
```bash
# Health check
curl http://localhost:8000/health

# List agents
curl -H "Authorization: Bearer demo-token" \
     http://localhost:8000/agents

# Run sample workflow
curl -X POST \
     -H "Authorization: Bearer demo-token" \
     -H "Content-Type: application/json" \
     -d '{"workflow_name": "financial_analysis_workflow", "parameters": {"symbol": "AAPL"}}' \
     http://localhost:8000/workflows/execute
```

### Manual Setup

**1. Install Dependencies:**
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install packages
pip install -r requirements.txt
pip install -e .
```

**2. Start Infrastructure:**
```bash
# Start Redis
redis-server

# Start PostgreSQL
pg_ctl -D /usr/local/var/postgres start

# Create database
createdb ai_agents
```

**3. Run Application:**
```bash
# Start API server
uvicorn production_deployment.api.main:app --reload --port 8000

# Start dashboard (in another terminal)
streamlit run agent_evaluation/dashboard/app.py --server.port 8501

# Start agent orchestrator (in another terminal)
python -m multi_agent_collaboration.orchestrator
```

## Staging Deployment

### Docker Swarm

**1. Initialize Swarm:**
```bash
# Initialize swarm mode
docker swarm init

# Deploy stack
docker stack deploy -c docker-compose.staging.yml ai-agents
```

**2. Configure Load Balancer:**
```bash
# Create external network
docker network create --driver overlay --attachable ai-agents-network

# Deploy Nginx load balancer
docker service create \
  --name ai-agents-lb \
  --network ai-agents-network \
  --publish 80:80 \
  --mount type=bind,source=./nginx.conf,target=/etc/nginx/nginx.conf \
  nginx:alpine
```

**3. Scale Services:**
```bash
# Scale API instances
docker service scale ai-agents_api=3

# Scale orchestrator instances
docker service scale ai-agents_orchestrator=2
```

### Kubernetes (Basic)

**1. Create Namespace:**
```bash
kubectl create namespace ai-agents
kubectl config set-context --current --namespace=ai-agents
```

**2. Create Secrets:**
```bash
kubectl create secret generic ai-agents-secrets \
  --from-literal=openai-api-key="your_openai_key" \
  --from-literal=anthropic-api-key="your_anthropic_key" \
  --from-literal=jwt-secret="your_jwt_secret" \
  --from-literal=database-url="your_database_url"
```

**3. Deploy Infrastructure:**
```bash
# Deploy Redis
kubectl apply -f production-deployment/kubernetes/redis.yml

# Deploy PostgreSQL
kubectl apply -f production-deployment/kubernetes/postgres.yml

# Wait for infrastructure
kubectl wait --for=condition=ready pod -l app=redis --timeout=300s
kubectl wait --for=condition=ready pod -l app=postgres --timeout=300s
```

**4. Deploy Application:**
```bash
# Deploy API
kubectl apply -f production-deployment/kubernetes/api.yml

# Deploy orchestrator
kubectl apply -f production-deployment/kubernetes/orchestrator.yml

# Deploy ingress
kubectl apply -f production-deployment/kubernetes/ingress.yml
```

## Production Deployment

### Advanced Kubernetes Setup

**1. Cluster Preparation:**
```bash
# Install necessary operators
kubectl apply -f https://github.com/prometheus-operator/prometheus-operator/releases/download/v0.68.0/bundle.yaml

# Install ingress controller
kubectl apply -f https://raw.githubusercontent.com/kubernetes/ingress-nginx/controller-v1.8.1/deploy/static/provider/cloud/deploy.yaml
```

**2. Persistent Storage:**
```bash
# Create storage classes
kubectl apply -f production-deployment/kubernetes/storage-class.yml

# Create persistent volumes
kubectl apply -f production-deployment/kubernetes/persistent-volumes.yml
```

**3. High Availability Setup:**
```yaml
# redis-ha.yml
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: redis-ha
spec:
  serviceName: redis-ha
  replicas: 3
  selector:
    matchLabels:
      app: redis-ha
  template:
    metadata:
      labels:
        app: redis-ha
    spec:
      containers:
      - name: redis
        image: redis:7-alpine
        command:
        - redis-server
        - /etc/redis/redis.conf
        ports:
        - containerPort: 6379
        volumeMounts:
        - name: config
          mountPath: /etc/redis
        - name: data
          mountPath: /data
      volumes:
      - name: config
        configMap:
          name: redis-config
  volumeClaimTemplates:
  - metadata:
      name: data
    spec:
      accessModes: ["ReadWriteOnce"]
      resources:
        requests:
          storage: 10Gi
```

**4. Auto-scaling Configuration:**
```yaml
# hpa.yml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: ai-agents-api-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: ai-agents-api
  minReplicas: 3
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80
```

**5. Deploy Production Stack:**
```bash
# Apply all configurations
kubectl apply -f production-deployment/kubernetes/

# Verify deployment
kubectl get pods
kubectl get services
kubectl get ingress

# Check application health
kubectl port-forward service/ai-agents-api 8000:8000
curl http://localhost:8000/health
```

### Monitoring Setup

**1. Prometheus Configuration:**
```yaml
# prometheus-config.yml
apiVersion: v1
kind: ConfigMap
metadata:
  name: prometheus-config
data:
  prometheus.yml: |
    global:
      scrape_interval: 15s
    scrape_configs:
    - job_name: 'ai-agents-api'
      static_configs:
      - targets: ['ai-agents-api:8000']
      metrics_path: /metrics
    - job_name: 'ai-agents-orchestrator'
      static_configs:
      - targets: ['ai-agents-orchestrator:8001']
      metrics_path: /metrics
```

**2. Grafana Dashboard:**
```bash
# Import predefined dashboards
kubectl create configmap grafana-dashboards \
  --from-file=production-deployment/monitoring/dashboards/

# Deploy Grafana
kubectl apply -f production-deployment/monitoring/grafana.yml
```

**3. Alerting Rules:**
```yaml
# alerting-rules.yml
groups:
- name: ai-agents.rules
  rules:
  - alert: HighErrorRate
    expr: rate(http_requests_total{status=~"5.."}[5m]) > 0.1
    for: 5m
    labels:
      severity: critical
    annotations:
      summary: High error rate detected
      description: "Error rate is {{ $value }} errors per second"
  
  - alert: HighResponseTime
    expr: histogram_quantile(0.95, rate(http_request_duration_seconds_bucket[5m])) > 5
    for: 10m
    labels:
      severity: warning
    annotations:
      summary: High response time detected
      description: "95th percentile response time is {{ $value }} seconds"
```

### Security Hardening

**1. Network Policies:**
```yaml
# network-policy.yml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: ai-agents-network-policy
spec:
  podSelector:
    matchLabels:
      app: ai-agents
  policyTypes:
  - Ingress
  - Egress
  ingress:
  - from:
    - podSelector:
        matchLabels:
          app: ai-agents
    ports:
    - protocol: TCP
      port: 8000
  egress:
  - to:
    - podSelector:
        matchLabels:
          app: redis
    ports:
    - protocol: TCP
      port: 6379
```

**2. Pod Security Standards:**
```yaml
# pod-security.yml
apiVersion: v1
kind: Pod
spec:
  securityContext:
    runAsNonRoot: true
    runAsUser: 1000
    fsGroup: 1000
  containers:
  - name: ai-agents-api
    securityContext:
      allowPrivilegeEscalation: false
      readOnlyRootFilesystem: true
      capabilities:
        drop:
        - ALL
```

**3. TLS Configuration:**
```bash
# Generate TLS certificates
openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
  -keyout tls.key -out tls.crt \
  -subj "/CN=ai-agents.yourdomain.com"

# Create TLS secret
kubectl create secret tls ai-agents-tls \
  --key tls.key --cert tls.crt
```

## Cloud Provider Specific Deployments

### AWS EKS

**1. Cluster Creation:**
```bash
# Install eksctl
curl --silent --location "https://github.com/weaveworks/eksctl/releases/latest/download/eksctl_$(uname -s)_amd64.tar.gz" | tar xz -C /tmp
sudo mv /tmp/eksctl /usr/local/bin

# Create cluster
eksctl create cluster \
  --name ai-agents-cluster \
  --version 1.28 \
  --region us-west-2 \
  --nodegroup-name ai-agents-nodes \
  --node-type m5.xlarge \
  --nodes 3 \
  --nodes-min 1 \
  --nodes-max 10 \
  --managed
```

**2. Load Balancer Setup:**
```bash
# Install AWS Load Balancer Controller
kubectl apply -k "github.com/aws/eks-charts/stable/aws-load-balancer-controller//crds?ref=master"

helm repo add eks https://aws.github.io/eks-charts
helm install aws-load-balancer-controller eks/aws-load-balancer-controller \
  -n kube-system \
  --set clusterName=ai-agents-cluster
```

**3. Storage Configuration:**
```bash
# Install EBS CSI driver
kubectl apply -k "github.com/kubernetes-sigs/aws-ebs-csi-driver/deploy/kubernetes/overlays/stable/?ref=master"
```

### Google GKE

**1. Cluster Creation:**
```bash
# Create GKE cluster
gcloud container clusters create ai-agents-cluster \
  --zone us-central1-a \
  --num-nodes 3 \
  --machine-type n1-standard-4 \
  --enable-autoscaling \
  --min-nodes 1 \
  --max-nodes 10
```

**2. Configure kubectl:**
```bash
gcloud container clusters get-credentials ai-agents-cluster \
  --zone us-central1-a
```

### Azure AKS

**1. Cluster Creation:**
```bash
# Create resource group
az group create --name ai-agents-rg --location eastus

# Create AKS cluster
az aks create \
  --resource-group ai-agents-rg \
  --name ai-agents-cluster \
  --node-count 3 \
  --node-vm-size Standard_D4s_v3 \
  --enable-cluster-autoscaler \
  --min-count 1 \
  --max-count 10 \
  --generate-ssh-keys
```

**2. Configure kubectl:**
```bash
az aks get-credentials \
  --resource-group ai-agents-rg \
  --name ai-agents-cluster
```

## Backup and Recovery

### Database Backup

**1. Automated Backup:**
```bash
# Create backup script
cat > backup-database.sh << 'EOF'
#!/bin/bash
DATE=$(date +"%Y%m%d_%H%M%S")
BACKUP_DIR="/backups"
DB_HOST="postgres-service"
DB_NAME="ai_agents"

# Create backup
pg_dump -h $DB_HOST -U postgres $DB_NAME > $BACKUP_DIR/backup_$DATE.sql

# Upload to cloud storage (example for AWS S3)
aws s3 cp $BACKUP_DIR/backup_$DATE.sql s3://your-backup-bucket/

# Cleanup old backups (keep last 7 days)
find $BACKUP_DIR -name "backup_*.sql" -mtime +7 -delete
EOF

chmod +x backup-database.sh
```

**2. Schedule Backups:**
```bash
# Add to crontab
echo "0 2 * * * /path/to/backup-database.sh" | crontab -
```

### Configuration Backup

**1. Kubernetes Resources:**
```bash
# Backup all configurations
kubectl get all --all-namespaces -o yaml > cluster-backup.yaml

# Backup specific namespace
kubectl get all -n ai-agents -o yaml > ai-agents-backup.yaml
```

**2. Secrets Backup:**
```bash
# Export secrets (be careful with sensitive data)
kubectl get secrets -n ai-agents -o yaml > secrets-backup.yaml
```

### Disaster Recovery

**1. Recovery Procedure:**
```bash
# 1. Restore infrastructure
kubectl apply -f cluster-backup.yaml

# 2. Restore secrets
kubectl apply -f secrets-backup.yaml

# 3. Restore database
psql -h postgres-service -U postgres ai_agents < backup_20231215_020000.sql

# 4. Verify services
kubectl get pods
curl http://your-domain.com/health
```

## Performance Tuning

### Application Optimization

**1. Connection Pooling:**
```python
# In production_deployment/api/database.py
from sqlalchemy.pool import QueuePool

engine = create_engine(
    DATABASE_URL,
    poolclass=QueuePool,
    pool_size=20,
    max_overflow=30,
    pool_pre_ping=True,
    pool_recycle=3600
)
```

**2. Redis Optimization:**
```bash
# Redis configuration
echo "maxmemory 2gb" >> /etc/redis/redis.conf
echo "maxmemory-policy allkeys-lru" >> /etc/redis/redis.conf
echo "save 900 1" >> /etc/redis/redis.conf
```

### Kubernetes Resource Optimization

**1. Resource Requests and Limits:**
```yaml
resources:
  requests:
    memory: "512Mi"
    cpu: "500m"
  limits:
    memory: "1Gi"
    cpu: "1000m"
```

**2. JVM Tuning (if using Java components):**
```yaml
env:
- name: JAVA_OPTS
  value: "-Xms512m -Xmx1g -XX:+UseG1GC"
```

## Troubleshooting

### Common Issues

**1. Pod Startup Issues:**
```bash
# Check pod status
kubectl describe pod <pod-name>

# Check logs
kubectl logs <pod-name> --previous

# Check events
kubectl get events --sort-by=.metadata.creationTimestamp
```

**2. Database Connection Issues:**
```bash
# Test database connectivity
kubectl exec -it <api-pod> -- psql $DATABASE_URL -c "SELECT 1"

# Check database logs
kubectl logs <postgres-pod>
```

**3. Performance Issues:**
```bash
# Check resource usage
kubectl top pods
kubectl top nodes

# Check metrics
curl http://your-domain.com/metrics
```

### Debugging Commands

```bash
# Port forward for local debugging
kubectl port-forward service/ai-agents-api 8000:8000

# Execute commands in pods
kubectl exec -it <pod-name> -- /bin/bash

# Copy files from pods
kubectl cp <pod-name>:/app/logs/app.log ./app.log

# Check service endpoints
kubectl get endpoints

# Describe service
kubectl describe service ai-agents-api
```

## Maintenance

### Regular Maintenance Tasks

**1. Update Dependencies:**
```bash
# Update Docker images
docker-compose pull
docker-compose up -d

# Update Kubernetes deployments
kubectl set image deployment/ai-agents-api api=your-registry/ai-agents:latest
```

**2. Clean Up Resources:**
```bash
# Remove unused Docker images
docker system prune -a

# Clean up completed pods
kubectl delete pod --field-selector=status.phase==Succeeded
```

**3. Certificate Renewal:**
```bash
# Renew Let's Encrypt certificates
certbot renew

# Update Kubernetes secrets
kubectl create secret tls ai-agents-tls --key=tls.key --cert=tls.crt --dry-run=client -o yaml | kubectl apply -f -
```

This deployment guide provides comprehensive instructions for deploying the AI Agent Examples system across various environments and platforms. For specific deployment scenarios or additional support, please refer to the platform-specific documentation or contact the development team.