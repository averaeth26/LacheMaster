import json
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
import itertools
from scipy.signal import argrelextrema


# --- Configuration ---
# Set the ID of the person (1, 2, or 3) and the frame number you want to inspect
TARGET_ID = 0


def calculateGroundDir(frameInfo):
    down = (frameInfo[13] + frameInfo[16]) / 2 - frameInfo[0]
    dUnit = down / np.linalg.norm(down)
    return dUnit


def angleBetween(a, b):
    cross = np.linalg.norm(np.cross(a, b))
    dot = np.dot(a, b)
    return np.degrees(np.arctan2(cross, dot))


def compareNearPoints(p, c, n):
    # print("POINTS:", abs(p-c))

    pSum = sum(list(itertools.chain(*abs(p - c))))
    nSum = sum(list(itertools.chain(*abs(c - n))))
    return pSum, nSum


def heightRelativeToBar(keypoints, dUnit):
    vector = keypoints[0] - (keypoints[13] + keypoints[16]) / 2
    height = np.dot(vector, dUnit)  # signed scalar along down_unit
    return float(height)


def calculateErrorScore(error):
    score = 5
    cutoffs = [5, 20, 50, 100]
    for cutoff in cutoffs:
        if error > cutoff:
            score -= 1
    return f"{score}/5"


def update(frameNum, angles, dU, heights, frames, SKELETON_CONNECTIONS):
    keypoints3d = list(frames.values())[frameNum]
    # print(len(keypoints3d))

    # Re-plot the skeleton for the new frame
    # Plot joints
    jointAngles = {}
    heights.append(heightRelativeToBar(keypoints3d, dU))
    # Plot limbs
    for i, limb in enumerate(SKELETON_CONNECTIONS):
        for limb2 in SKELETON_CONNECTIONS[i + 1:]:
            shared = set(limb).intersection(limb2)
            if shared:
                shared_joint = list(shared)[0]
                limbOther = limb[0] if limb[1] == shared_joint else limb[1]
                limb2Other = limb2[0] if limb2[1] == shared_joint else limb2[1]

                v1 = keypoints3d[limbOther] - keypoints3d[shared_joint]
                v2 = keypoints3d[limb2Other] - keypoints3d[shared_joint]

                theta = angleBetween(v1, v2)

                if not np.isnan(theta):
                    if shared_joint not in jointAngles:
                        jointAngles[shared_joint] = float(theta)
                    else:
                        jointAngles[shared_joint] = float(min(jointAngles[shared_joint], theta))

        angles[frameNum] = jointAngles

    return angles, heights


def compare2Videos(optimalVideoPath, comparisonVideoPath):
    # optimalPath = "vis_results/human3d/predictions/video10.json"
    # comparisonPath = "vis_results/human3d/predictions/video11.json"
    optimalPath = optimalVideoPath
    comparisonPath = comparisonVideoPath
    print(comparisonPath, optimalPath)

    minKneeAngles = []
    minHipAngles = []
    maxHeights = []

    # --- Define the Skeleton Connections ---
    # This defines which keypoints to connect with lines
    # This is a common skeleton structure for 3D pose
    skeletonConnections = [
        [0, 1], [1, 2], [2, 3], [0, 4], [4, 5], [5, 6], [0, 7], [7, 8],
        [8, 9], [9, 10], [8, 11], [11, 12], [12, 13], [8, 14], [14, 15],
        [15, 16]
    ]

    # --- Main Inspector Script ---
    for file in (optimalPath, comparisonPath):
        try:
            with open(file, 'r') as f:
                # Load the JSON data
                all_people_data = json.load(f)
                # print(np.array(all_people_data[TARGET_FRAME]["instances"][TARGET_ID]["keypoints"]))
        except FileNotFoundError:
            print(f"Error: Data file not found at '{comparisonPath}'")
            exit()

        # print(len(all_people_data))

        frames = dict()
        threshold = 10
        # Find the specific frame data for the target person
        for frame, _ in enumerate(all_people_data):
            # print(len(all_people_data[frame]["instances"]))
            curr = np.array(all_people_data[frame]["instances"][-1]["keypoints"])
            prev1 = np.array(all_people_data[max(0, frame-1)]["instances"][-1]["keypoints"])
            next1 = np.array(all_people_data[min(len(all_people_data)-1, frame+1)]["instances"][-1]["keypoints"])
            prevSum, nextSum = compareNearPoints(prev1, curr, next1)
            if prevSum > threshold and nextSum > threshold:
                continue
            if prevSum > threshold and frame == len(all_people_data) - 1:
                continue
            if nextSum > threshold and frame == 0:
                continue
            if len(all_people_data[frame]["instances"]) > TARGET_ID:
                frames[frame] = np.array(all_people_data[frame]["instances"][TARGET_ID]["keypoints"])
                continue
            frames[frame] = np.array(all_people_data[frame]["instances"][-1]["keypoints"])

        # print("FRAMES", frames.keys())
        downUnit = calculateGroundDir(list(frames.values())[0])

        angles = [None] * len(frames)
        heights = []

        # This function is called for each frame of the animation

        # --- Create and Display the Animation ---
        # Create the animation object
        # interval is the delay between frames in milliseconds (e.g., 33ms for ~30 FPS)
        # for keypointData in frames:
        #     update(keypointData)

        for i, _ in enumerate(frames):
            angles, heights = update(i, angles, downUnit, heights, frames, skeletonConnections)
        print("KNEE ANGLES:", dict(zip(frames.keys(), [round((angle[2]+angle[5])/2, 2) for angle in angles])))
        print("HIP ANGLES:", dict(zip(frames.keys(), [round((angle[1]+angle[4])/2, 2) for angle in angles]))) # Not giving perfect data ATM
        print("HEIGHTS:", dict(zip(frames.keys(), heights)))
        minKneeAngles.append(min([round((angle[2]+angle[5])/2, 2) for angle in angles]))
        minHipAngles.append(min([round((angle[1]+angle[4])/2, 2) for angle in angles]))
        maxHeights.append(max(heights))

    print(minKneeAngles)
    print(minHipAngles)
    print(maxHeights)
    maxHeights = [height+0.2 for height in maxHeights] # Offset of 0.2 because bar height scoring shouldn't necessitate that you go above the bar
    percentErrorKnees = abs(minKneeAngles[0]-minKneeAngles[1])/abs(max(minKneeAngles))*100
    percentErrorHips = abs(minHipAngles[0]-minHipAngles[1])/abs(max(minHipAngles))*100
    percentErrorHeights = abs(maxHeights[0]-maxHeights[1])/abs(max(maxHeights))*100
    print(percentErrorKnees, percentErrorHips, percentErrorHeights)
    print(calculateErrorScore(percentErrorKnees), calculateErrorScore(percentErrorHips), calculateErrorScore(percentErrorHeights))
    return calculateErrorScore(percentErrorKnees), calculateErrorScore(percentErrorHips), calculateErrorScore(percentErrorHeights)


# optimalPath = "vis_results/human3d/predictions/video10.json"
# comparisonPath = "vis_results/human3d/predictions/video11.json"
# compare2Videos(optimalPath, comparisonPath)
