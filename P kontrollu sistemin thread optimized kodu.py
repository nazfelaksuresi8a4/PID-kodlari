import numpy as np 
import cv2 as cv
import os 
from ultralytics import YOLO
import threading 
from keyboard import is_pressed
import time 

'''model datas'''
DATA_PATH = 'dataset/data.yaml'
EPOCH = 10
BATCH_SIZE = 32
IMG_SIZE = 512

'''model train - load side'''
model = None
abs_path = 'model_file'
model_name = 'ball_detect_model.pt'

model_directory = os.path.join(abs_path,model_name)


'''HSV COLOR RANGES'''
lower_range_1 = np.array([0, 48, 80], dtype=np.uint8)
upper_range_1 = np.array([25, 255, 255], dtype=np.uint8)

lower_range_2 = np.array([170, 48, 80], dtype=np.uint8)
upper_range_2 = np.array([179, 255, 255], dtype=np.uint8)

'''IMAGE PROCESSER'''
morph_kernel = np.ones((8,8),dtype=np.uint8)
MAX_PIXEL_ERROR = 25

'''SERVO PAN-TILT DEGRES AND P-PROPORTIONAL'''
pan,tilt = 90,90
P = 0.0008

'''DATA SETTINGS'''
output_data = []
last_masked_image = None

'''THREAD EVENTS'''
event = threading.Event()


def model_function(model_):
    global output_data,event
    N = 512
    while event.is_set() != True:
        if last_masked_image is not None:
            model_results = model(last_masked_image,verbose=False)

            output_data = []

            for results in model_results:
                for result in results:
                    coordinates = result.boxes.xywh[0]
                    x,y,w,h = map(int,coordinates)

                    px1,py1 = x - w // 2, y - h // 2
                    px2,py2 = x + w // 2, y + h // 2 

                    output_data.append((px1,px2,py1,py2))


if os.path.exists(model_directory):
    model = YOLO(model_directory)

else:
    os.makedirs(abs_path,exist_ok=True)

    pretrained_model = YOLO('yolov8n.pt')

    pretrained_model.train(data=DATA_PATH,
                epochs=EPOCH,
                batch=BATCH_SIZE,
                imgsz=IMG_SIZE)

    pretrained_model.save(model_directory)

    model = YOLO(model_directory)

def tracker_function():
    global model,morph_kernel,pan,tilt,P,last_masked_image

    if model:
        capture = cv.VideoCapture(0)

        while capture.isOpened() and event.is_set() != True:
            ret,frame = capture.read()

            if not ret:
                print('Akistan goruntu cekilemedi')
                continue

            W,H = frame.shape[:2][::-1]
            W_o,H_o = W // 2, H // 2

            hsv_matlike = cv.cvtColor(frame,cv.COLOR_BGR2HSV)

            mask_1 = cv.inRange(hsv_matlike,lower_range_1,upper_range_1)
            mask_2 = cv.inRange(hsv_matlike,lower_range_2,upper_range_2)
            mask = mask_1 + mask_2

            mask = cv.morphologyEx(mask,cv.MORPH_OPEN,kernel=morph_kernel)
            mask = cv.morphologyEx(mask,cv.MORPH_CLOSE,kernel=morph_kernel)

            last_masked_image = cv.bitwise_and(frame,frame,mask=mask)

            for px1,px2,py1,py2 in output_data:
                frame = cv.rectangle(img=frame,
                                    pt1=(px1,py1),
                                    pt2=(px2,py2),
                                    color=(0,255,0),
                                    thickness=1)

                x_o,y_o = (px1 + px2) // 2, (py1 + py2) // 2

                XO_error,YO_error = x_o - W_o, y_o - H_o

                if abs(XO_error) > MAX_PIXEL_ERROR:
                    pan -= XO_error * P

                if abs(YO_error) > MAX_PIXEL_ERROR:
                    tilt += YO_error * P

                pan,tilt = max(0,min(180,pan)),max(0,min(180,tilt))

                print('pan servo degres: {}      ||      tilt servo degres: {}'.format(pan,tilt))

                frame = cv.circle(img=frame,
                                center=(x_o,y_o),
                                radius=16,
                                color=(255,0,255),
                                thickness=1)


            cv.imshow('frame',frame)
            cv.imshow('mask',mask)

            if is_pressed('esc'):
                event.set()
                cv.destroyAllWindows()

            cv.waitKey(25)



    else:
        print('Model bulunamadi')


if __name__ == "__main__":
    worker_thread = threading.Thread(target=model_function,
                                 args=(model,))
    worker_thread.start()
    tracker_function()
    worker_thread.join(timeout=2.0)
