# Multi-stage production build: compile Vite React/TS assets, serve via Nginx
# with reverse proxy for /api/* (including SSE streaming).
FROM node:22-alpine AS builder

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY index.html tsconfig.json tsconfig.app.json tsconfig.node.json vite.config.ts ./
COPY public ./public
COPY src ./src

# Keep VITE_API_BASE empty so the browser uses same-origin relative /api/* paths
# routed by Nginx to the backend container (never hardcode localhost).
ENV VITE_API_BASE=""
RUN npm run build

FROM nginx:1.27-alpine AS runtime

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /app/dist /usr/share/nginx/html

EXPOSE 80

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD wget -q --spider http://127.0.0.1:80/ || exit 1

CMD ["nginx", "-g", "daemon off;"]
