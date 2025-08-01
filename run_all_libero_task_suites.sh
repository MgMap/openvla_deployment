#!/bin/bash
# filepath: run_all_libero_tasks.sh

# Configuration
MODEL_FAMILY="openvla"
PRETRAINED_CHECKPOINT="openvla/openvla-7b"  # Update this path
CENTER_CROP="True"
USE_WANDB="True"  # Set to True if you want to use wandb
WANDB_PROJECT="libero-evaluation"
WANDB_ENTITY="mgmap-uc-san-diego"  # Update this
RUN_ID_NOTE="full_evaluation"
NUM_TRIALS_PER_TASK=10  # Number of trials per task

# Create timestamped results directory
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
BASE_RESULTS_DIR="./libero_evaluation_${TIMESTAMP}"
mkdir -p $BASE_RESULTS_DIR

# Task suites to evaluate
TASK_SUITES=("libero_spatial" "libero_object" "libero_goal" "libero_10" "libero_90")

# Function to run evaluation for a single task suite
run_task_suite() {
    local task_suite=$1
    local task_dir="${BASE_RESULTS_DIR}/${task_suite}"
    
    echo "========================================="
    echo "Starting evaluation for: $task_suite"
    echo "Results will be saved to: $task_dir"
    echo "========================================="
    
    # Create task-specific directory
    mkdir -p $task_dir
    
    # Run the evaluation
    python experiments/robot/libero/run_libero_eval.py \
        --model_family $MODEL_FAMILY \
        --pretrained_checkpoint $PRETRAINED_CHECKPOINT \
        --task_suite_name $task_suite \
        --center_crop $CENTER_CROP \
        --run_id_note "${RUN_ID_NOTE}_${task_suite}" \
        --use_wandb $USE_WANDB \
        --wandb_project $WANDB_PROJECT \
        --wandb_entity $WANDB_ENTITY \
        --num_trials_per_task $NUM_TRIALS_PER_TASK \
        --local_log_dir $task_dir
    
    echo "Completed evaluation for: $task_suite"
    echo "Results saved in: $task_dir"
    echo ""
}

# Function to create organized summary
create_summary() {
    local summary_file="${BASE_RESULTS_DIR}/evaluation_summary.txt"
    echo "LIBERO Evaluation Summary" > $summary_file
    echo "=========================" >> $summary_file
    echo "Date: $(date)" >> $summary_file
    echo "Model: $MODEL_FAMILY" >> $summary_file
    echo "Checkpoint: $PRETRAINED_CHECKPOINT" >> $summary_file
    echo "Trials per task: $NUM_TRIALS_PER_TASK" >> $summary_file
    echo "" >> $summary_file
    
    # Extract success rates from log files
    for task_suite in "${TASK_SUITES[@]}"; do
        echo "Task Suite: $task_suite" >> $summary_file
        task_dir="${BASE_RESULTS_DIR}/${task_suite}"
        
        if [ -d "$task_dir" ]; then
            # Find log files
            log_files=$(find "$task_dir" -name "*.txt" -type f | grep -v task_summary)
            
            if [ ! -z "$log_files" ]; then
                # Extract final success rate
                for log_file in $log_files; do
                    success_rate=$(tail -10 "$log_file" | grep -i "success rate" | tail -1)
                    if [ ! -z "$success_rate" ]; then
                        echo "  $success_rate" >> $summary_file
                        break
                    fi
                done
            fi
            
            # Count rollout videos
            rollout_dir="${task_dir}/rollouts/${task_suite}"
            if [ -d "$rollout_dir" ]; then
                total_videos=$(find "$rollout_dir" -name "*.mp4" | wc -l)
                success_videos=$(find "$rollout_dir" -name "*success*.mp4" | wc -l)
                echo "  Total videos: $total_videos" >> $summary_file
                echo "  Success videos: $success_videos" >> $summary_file
            fi
        fi
        echo "" >> $summary_file
    done
    
    echo "Summary saved to: $summary_file"
}

# Main execution
echo "Starting LIBERO evaluation across all task suites..."
echo "Results directory: $BASE_RESULTS_DIR"
echo "Pretrained checkpoint: $PRETRAINED_CHECKPOINT"
echo "Trials per task: $NUM_TRIALS_PER_TASK"
echo ""

# Run evaluation for each task suite
for task_suite in "${TASK_SUITES[@]}"; do
    run_task_suite $task_suite
done

echo "========================================="
echo "All evaluations completed!"
echo "Results organized in: $BASE_RESULTS_DIR"
echo "========================================="

# Create summary
create_summary

# Create a quick overview
echo ""
echo "Directory structure:"
tree $BASE_RESULTS_DIR -L 3 2>/dev/null || find $BASE_RESULTS_DIR -type d | head -20

echo ""
echo "Evaluation complete! Check $BASE_RESULTS_DIR for results."