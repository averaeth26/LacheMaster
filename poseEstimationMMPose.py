import os
import pickle
from mmpose.apis import MMPoseInferencer
import mmpretrain.models

# Configuration
outputDir = 'vis_results/human3d/visualizations'
predDir = 'vis_results/human3d/predictions'


# Create the output directory if it doesn't exist
os.makedirs(outputDir, exist_ok=True)
os.makedirs(predDir, exist_ok=True)

print("Initializing the 2D pose inferencer...")
# Load Inferencer
inferencer = MMPoseInferencer(
    pose2d='vitpose',
    pose3d='human3d'
)

def runInferencerOnFile(fileName):
    print(f"Processing video: {fileName}")
    resultGenerator = inferencer(
        fileName,
        vis_out_dir=outputDir,
        use_oks_tracking=True,
        pred_out_dir=predDir,
        draw_bbox=True,
        show=False, # Initiates a live preview window, turned off for speed reasons
    )

    # This loop runs the predictions and saves the visualization
    for _ in resultGenerator:
        pass

    print(f"Finished! Visualized video saved in '{outputDir}'.")