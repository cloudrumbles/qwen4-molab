#!/usr/bin/env bash
SSH_DIR="$HOME/.ssh"
TUNNEL_PORT=18000
PORT=8000
while true; do
  ssh -N -i "$SSH_DIR/molab_tunnel" -o IdentitiesOnly=yes -o UserKnownHostsFile="$SSH_DIR/known_hosts" \
    -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 \
    -R "localhost:$TUNNEL_PORT:127.0.0.1:$PORT" "<user>@<my-server>"
  echo "tunnel exited $? at $(date)"
  sleep 5
done
