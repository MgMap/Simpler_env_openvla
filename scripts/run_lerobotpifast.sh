# XDG_RUNTIME_DIR=/usr/lib
# LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH}"

model_name=lerobotpifast

tasks=(
    bridge.sh    
    drawer_variant_agg.sh
    drawer_visual_matching.sh
    move_near_variant_agg.sh
    move_near_visual_matching.sh
    pick_coke_can_variant_agg.sh
    pick_coke_can_visual_matching.sh
    put_in_drawer_variant_agg.sh
    put_in_drawer_visual_matching.sh
)

ckpts=(
    lerobot/pi0fast_base
)
device=0
action_ensemble_temp=-0.8

for ckpt_path in ${ckpts[@]}; do    
    
    logging_dir=results/$(basename $ckpt_path)${action_ensemble_temp}
    mkdir -p $logging_dir
    echo "🚀 Running tasks for checkpoint: $ckpt_path"
    
    for i in ${!tasks[@]}; do
        task=${tasks[$i]}
        echo "Running task $((i+1))/${#tasks[@]}: $task"
        
        # Use GPU 0 for all tasks (single GPU setup)
        CUDA_VISIBLE_DEVICES=0 GPU_IDX=0 bash scripts/$task $ckpt_path $model_name $action_ensemble_temp $logging_dir $device
        
        # Check if task completed successfully
        if [ $? -ne 0 ]; then
            echo "❌ Task $task failed!"
        else
            echo "✅ Task $task completed successfully"
        fi
        
        # Optional: Clear GPU memory between tasks
        python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
    done

    # statistics evaluation results
    echo "🚀 all tasks DONE! Calculating metrics..."
    python tools/calc_metrics_evaluation_videos.py \
        --log-dir-root $logging_dir \
        >>$logging_dir/total.metrics
        
    echo "✅ Evaluation complete! Results saved to: $logging_dir"
done