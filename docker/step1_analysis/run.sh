#!/bin/bash
# Start script of osteovision-analysis (replaces the base image's /root/run.sh).
#
# With a command, runs it as the user "user"; the image's default command is
# Jupyter Lab, which then prints its own access token. Without a command, opens
# an interactive shell. It never starts an SSH server and never starts Jupyter
# without a token.

# Keep runtime variables set by schedulers and the GPU runtime.
env | grep '^SLURM_\|^NVIDIA_' >> /etc/environment 2>/dev/null || true
echo "PYTHONUNBUFFERED=1" >> /etc/environment 2>/dev/null || true

if [ -n "$CODEBASE" ] && cd "$CODEBASE" 2>/dev/null; then
  echo "CODEBASE=$CODEBASE" >> /etc/environment 2>/dev/null || true
else
  cd /app
fi

if [ "$#" -eq 0 ]; then
  echo "No command given, starting an interactive shell"
  exec sudo --user=user --set-home /bin/bash
fi
printf "Executing command: %s\n\n" "$*"
exec sudo --user=user --set-home "$@"
