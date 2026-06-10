#!/bin/bash

# Scitrera image recipe (external pre-built container; see deepseek-v4-flash-drew.yaml)
DOTENV_CONTAINER_NAME=vllm_deepseek_v4_flash_prod nohup ./run-recipe.sh deepseek-v4-flash-drew --no-ray --tp 2 --name vllm_deepseek_v4_flash_prod > deepseek-v4-flash.log 2>&1 < /dev/null &

echo "Launch script running. Check deepseek-v4-flash.log for progress"
