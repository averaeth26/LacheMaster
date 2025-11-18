from flask import Flask, render_template, request, redirect, url_for
from poseEstimationMMPose import runInferencerOnFile, outputDir
from compare3dSkeletons import compare2Videos
import os
import subprocess


def convertForWeb(inputPath, outputPath):
    ffmpegPath = "C:\\Users\\Ethan\\ffmpeg\\bin\\ffmpeg.exe"
    command = [
        ffmpegPath,
        '-y',                # overwrite
        '-i', inputPath,
        '-vcodec', 'libx264',   # Browser-friendly video codec
        '-acodec', 'aac',       # Browser-friendly audio codec
        '-pix_fmt', 'yuv420p',  # REQUIRED for Chrome/Firefox
        '-movflags', 'faststart',  # enables streaming
        outputPath
    ]
    print("Running FFmpeg:", " ".join(command))
    subprocess.run(command, check=True)
    print("Created web-safe video:", outputPath)


app = Flask(__name__, static_folder="static")

#TODO: Research if I can get frames from the video (the frame at which each relevant max/min occurred) and display them on the webpage below the scores (or maybe when you click on the scores)
"""
Score Categories:
- Knee Drive
- Hip "Pop"
- Backswing Height (Height Above Bar)
"""

@app.route('/')
def homePage():
    return render_template('homePage.html')

@app.route('/stats')
def statsPage():
    kneeDriveScore = request.args.get('kneeDriveScore', type=str)
    hipPopScore = request.args.get('hipPopScore', type=str)
    backswingHeightScore = request.args.get('backswingHeightScore', type=str)
    visualizationPath = request.args.get('visualizationPath', type=str)

    print(kneeDriveScore)
    print(hipPopScore)
    print(backswingHeightScore)
    return render_template('statsPage.html',
                           kneeDriveScore=kneeDriveScore,
                           hipPopScore=hipPopScore,
                           backswingHeightScore=backswingHeightScore,
                           visualizationPath=visualizationPath
                           )

@app.route('/', methods=['POST'])
def upload_file():
    uploadedFile = request.files['file']
    if uploadedFile.filename != '':
        outputDirLength = len([name for name in os.listdir(outputDir) if os.path.isfile(os.path.join(outputDir, name))])
        filePath = f"inputVideoDir/video{outputDirLength}.mp4"
        uploadedFile.save(filePath)
        runInferencerOnFile(filePath)
        jsonPath = f"vis_results/human3d/predictions/video{outputDirLength}.json"
        visualizationPath = f"vis_results/human3d/visualizations/video{outputDirLength}.mp4"
        videoPath = f"visualizations/video{outputDirLength}.mp4"
        convertForWeb(visualizationPath, "static/" + videoPath)
        kDScore, hPScore, heightScore = compare2Videos(jsonPath, "vis_results/human3d/predictions/video10.json")
    return redirect(url_for('statsPage',
                            kneeDriveScore=kDScore,
                            hipPopScore=hPScore,
                            backswingHeightScore=heightScore,
                            visualizationPath=videoPath))


if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)