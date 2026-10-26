# ==============================================================================
# Enterprise Knowledge Engine — Frontend Nginx Production Image
# Lightweight Alpine image with reverse-proxy support for SSE streaming
# ==============================================================================
FROM nginx:alpine

# Remove default nginx website
RUN rm -rf /usr/share/nginx/html/* /etc/nginx/conf.d/default.conf

# Copy custom reverse-proxy nginx configuration
COPY nginx.conf /etc/nginx/conf.d/default.conf

# Copy frontend static application assets
COPY . /usr/share/nginx/html/

# Expose HTTP port
EXPOSE 80

# Run nginx in foreground
CMD ["nginx", "-g", "daemon off;"]
