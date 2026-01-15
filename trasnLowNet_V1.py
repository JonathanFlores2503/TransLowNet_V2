import os
import cv2
import time
import torch
import numpy as np
from models_Inference import Detector_VAD, violenceOneCrop, Model_V3_Connection


def indexClipSampling(lengthWholeVideo, sampling_rate, clipSize):
    listIndexVideo = []
    flagList = 0
    total_frames_needed = sampling_rate * clipSize
    max_clips = lengthWholeVideo // total_frames_needed

    for _ in range(max_clips):
        listIndexClip = []
        for _ in range(clipSize):
            indexFrame = flagList % lengthWholeVideo  # rebobinar si se pasa
            flagList += sampling_rate
            listIndexClip.append(indexFrame)
        listIndexVideo.append(listIndexClip)

    return listIndexVideo

def centralCrop(clip, target_size=320):
    _, h, w, _ = clip.shape
    top = (h - target_size) // 2
    left = (w - target_size) // 2
    return clip[:, top:top + target_size, left:left + target_size, :]

def featuresExtractor_OneVideo(net, pathVideoFrames, sampling_rate, clipSize = 16, crop_size=224):
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = "cpu"
    listFrames = os.listdir(pathVideoFrames)
    listFrames = sorted(listFrames)
    addIndexFrame = 0
    while len(listFrames) % clipSize != 0:
        listFrames.append(listFrames[addIndexFrame])
        addIndexFrame += 1

    indexWholeVideo = indexClipSampling(len(listFrames), sampling_rate, clipSize)

    for clips in range(len(indexWholeVideo)):
        clipFrames = []

        for indexClip in indexWholeVideo[clips]:
            clipFrames.append(listFrames[indexClip])

        clipListPathFullFrame = []
        for nameframe in clipFrames:
            pathFullFrames = os.path.join(pathVideoFrames, nameframe)
            clipListPathFullFrame.append(pathFullFrames)
        clip = []
        for frame_path in clipListPathFullFrame:
            img = cv2.imread(frame_path)
            if img is None:
                raise RuntimeError(f"Failed to read frame: {frame_path}")
            h, w = img.shape[:2]
            scale = crop_size / min(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            clip.append(rgb)

        clip = np.stack(clip, axis=0)
        clip = torch.from_numpy(clip).float() / 255.0
        clip = centralCrop(clip, target_size=crop_size)
        clip = clip.permute(3, 0, 1, 2)
        mean_tensor = torch.tensor(mean, device=clip.device).view(1, 3, 1, 1, 1)
        std_tensor = torch.tensor(std, device=clip.device).view(1, 3, 1, 1, 1)
        clip = (clip - mean_tensor) / std_tensor # torch.Size([1, 3, 16, 320, 320])
        clip = clip.float().to(next(net.parameters()).device)

        with torch.no_grad():
            modelFeatures = net(clip)  # salida con shape: [1, C, T, H, W]
            modelFeatures = modelFeatures.squeeze(0)  # shape: [C, T, H, W]
            modelFeatures = modelFeatures.mean(dim=(1, 2, 3))  # promedio sobre T, H, W → shape: [C]
            modelFeatures = modelFeatures.unsqueeze(0)  # shape: [1, C]

    return modelFeatures

model_transform_params  = {
    "x3d_s": {
        "side_size": 182,
        "crop_size": 182,
        "num_frames": 13,
        "sampling_rate": 6,
    },
    "x3d_m": {
        "side_size": 256,
        "crop_size": 256,
        "num_frames": 16,
        "sampling_rate": 5,
    },
    "x3d_l": {
        "side_size": 320,
        "crop_size": 320,
        "num_frames": 16,
        "sampling_rate": 5,
    }
}

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = "cpu"
selectStudyMode = 1
nameModel =  ["x3d_l","x3d_m","x3d_s"]
model_name = nameModel[selectStudyMode]
modeFullClass = True  # True 13 Classes, False 09 Classes
modeCapureVideo = False # True --> Stream, False --> Offline
modeFe = True  # True Camera + FullModels, False Camera
crop_size = model_transform_params[model_name]["crop_size"]
num_frames = model_transform_params[model_name]["num_frames"]
sampling_rate = model_transform_params[model_name]["sampling_rate"]
frameC = 3
mainSaveFrames_Path = "./FrameStream"
os.makedirs(mainSaveFrames_Path, exist_ok=True)
FeModel = torch.hub.load('facebookresearch/pytorchvideo', model_name, pretrained=True)




#////////////////// FE Model ////////////////// # 
FeModel = FeModel.eval()
FeModel = FeModel.to(device)
del FeModel.blocks[-1]
#////////////////// FE Model ////////////////// # 


#////////////////// Detector Model ////////////////// # 
weightsDetectorName = [
    "13_0.7962_x3d_l_maxScore_MIL_BERT_MB.pkl",
    "13_0.8352_x3d_m_maxScore_MIL_BERT_MB.pkl",
    "13_0.7959_x3d_s_maxScore_MIL_BERT_MB.pkl"
]
weightsDetectorName = weightsDetectorName[selectStudyMode]
modelWigth_path_Detection = f"./weightsEl_Salvador/{model_name}/{weightsDetectorName}"
mean = [0.45, 0.45, 0.45]
std = [0.225, 0.225, 0.225]

if model_name == "x3d_l":
    DetectorModel = Detector_VAD(192)
else:
    DetectorModel = Model_V3_Connection(192)
state_dict = torch.load(
    modelWigth_path_Detection,
    map_location=torch.device("cpu")
)
state_dict = {
    k.replace("module.", ""): v
    for k, v in state_dict.items()
}
DetectorModel.load_state_dict(state_dict)
DetectorModel = DetectorModel.to(device).eval()
#////////////////// Detector Model ////////////////// # 


#////////////////// Classification Model ////////////////// # 
if modeFullClass:
    weightsClassName = [
        "13_0.3061_x3d_l_0.1_winSliding_MIL_MODI_M.pkl",
        "13_0.3159_x3d_m_0.1_winSliding_MIL_MODI_M.pkl",
        "13_0.2953_x3d_l_0.1_winSliding_MIL_MODI_M.pkl"
    ]
    nClasses = 13
else:
    weightsClassName = [
        "09_0.3372_x3d_l_0.1_winSliding_MIL_MODI_M.pkl",
        "09_0.3102_x3d_m_0.1_winSliding_MIL_MODI_M.pkl",
        "09_0.3034_x3d_s_0.1_winSliding_MIL_MODI_M.pkl"
    ]
    nClasses = 9

weightsClassName = weightsClassName[selectStudyMode]
modelWigth_path_Classification = f"./weightsEl_Salvador/{model_name}/{weightsClassName}"

classModel = violenceOneCrop(192, nClasses)
state_dict = torch.load(
    modelWigth_path_Classification,
    map_location=torch.device("cpu")
)
state_dict = {
    k.replace("module.", ""): v
    for k, v in state_dict.items()
}

classModel.load_state_dict(state_dict)
classModel = classModel.to(device).eval()


abnormalClasses = ['Abuse',         
                  'Arrest', 
                  'Arson', 
                  'Assault', 
                  'Burglary', 
                  'Explosion', 
                  'Fighting', 
                  'RoadAccidents', 
                  'Robbery', 
                  'Shooting', 
                  'Shoplifting', 
                  'Stealing', 
                  'Vandalism',
                  'Normal']
#////////////////// Classification Model ////////////////// # 
temporalFrames = num_frames * sampling_rate
os.makedirs(mainSaveFrames_Path, exist_ok=True)


scoresThr = 0.004146758

countClips = 0
frame_count = 0
timeFull = []
frames = []
video_path = "./Shoplifting028_x264.mp4"
cap = cv2.VideoCapture(video_path)
start_time = time.time()


while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_count == temporalFrames:
        if modeFe:
            featuresX3D  = featuresExtractor_OneVideo(FeModel, mainSaveFrames_Path, sampling_rate, num_frames, crop_size)
            with torch.no_grad():
                scores = DetectorModel(featuresX3D)
                
            
                if scores >= scoresThr:
                    classPred = classModel(featuresX3D)
                    pred = list(classPred.cpu().detach().numpy())
                    classAbnormal = np.argmax(pred, axis=-1).item()
                else:
                    classAbnormal = 13
            finish_time = time.time()
            timeFull.append(finish_time - start_time)
            print(f"Clip: {countClips}, label: {abnormalClasses[classAbnormal]}, Score: {scores}, Frames: {temporalFrames}, sizeFeatures: {featuresX3D.shape}, InferenceTime: {finish_time - start_time}")
        else:
            finish_time = time.time()
            timeFull.append(finish_time - start_time)
            print(f"Clip: {countClips}, Frames: {temporalFrames}, InferenceTime: {finish_time - start_time}")
        countClips += 1
        frame_count = 0
        start_time = time.time()


    frame_count += 1
    frame_path = os.path.join(mainSaveFrames_Path, f"frame_{frame_count:02d}.png")
    cv2.imwrite(frame_path, frame)


meanTimeInference = sum(timeFull)/len(timeFull)
print(f"Frames per Clips: {sampling_rate * num_frames}, FPS: {(sampling_rate * num_frames) / meanTimeInference}, Inference time average: {meanTimeInference}")
print(meanTimeInference)
cap.release()
