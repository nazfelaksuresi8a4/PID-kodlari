import numpy as np      #matematiksel işlemler ve hsv renk kodlari icin
import cv2 as cv        #goruntu isleme icin
import os               #dosya kontrolleri ve model yonetimi icin
from ultralytics import YOLO    #goruntu isleme modeli ve gercek zamanli obje tespiti icin
import threading                #paralel islem gucu icin
from keyboard import is_pressed    #basilan tusların algilanmasi ve planli kesme icin

'''model datas'''
DATA_PATH = 'dataset/data.yaml'     #model yolu
EPOCH = 10                          #epok sayisi
BATCH_SIZE = 32                     #batch boyutu // epok basina adim sayisi = veri seti boyu / batch boyutu
IMG_SIZE = 512                      #gorsel boyutu // piksel cinsinden

'''model train - load side'''
model = None                        #model
abs_path = 'model_file'             #modelin depolanacagi klasor
model_name = 'ball_detect_model.pt'     #modelin ismi

model_directory = os.path.join(abs_path,model_name)     #model dosyasına modelin ismini ekler


'''HSV COLOR RANGES'''
lower_range_1 = np.array([0, 48, 80], dtype=np.uint8)
upper_range_1 = np.array([25, 255, 255], dtype=np.uint8)

lower_range_2 = np.array([170, 48, 80], dtype=np.uint8)
upper_range_2 = np.array([179, 255, 255], dtype=np.uint8)           #hsv renk aralıkları secilir -> kirmizi icin

'''IMAGE PROCESSER'''
morph_kernel = np.ones((8,8),dtype=np.uint8)            #morfolojik islemler icin 1'lerden olusan 8x8 lik 8 bitlik bir tanımsız tamsayı grubundan olusan kernel vektörü tanimlanir
MAX_PIXEL_ERROR = 25                                    #P oransal kontrol icin maksimum piksel hatasi // piksel cinsinden

'''SERVO PAN-TILT DEGRES AND P-PROPORTIONAL'''
pan,tilt = 90,90            #servonun pan ve tilt acilari
P = 0.0008                  #P oransal degeri 

'''DATA SETTINGS'''
output_data = []           #px1,px2,py1,py2 verilerinin depolanacagi vektor
last_masked_image = None   #guncel maskelenmis gorsel

'''THREAD EVENTS'''
event = threading.Event() #thread eylemi // thread safe durdurma icin gerekir


def model_function(model_):     #model ve goruntu gosterme / cizim islemlerini ayiran agir islemleri yapan ana olarak model tarafi islemleri yapan fonksiyon
    global output_data,event

    while event.is_set() != True:       #durdurma eventi tetiklenmediyse dongu baslar
        if last_masked_image is not None:           #maskelenmis matris gercekten varsa dongu devam eder
            model_results = model(last_masked_image,verbose=False)      #model maskeli gorsel uzerinde terminale bilgi vermeden analiz yapar ve koordinat verisi cikarir

            output_data = []    #output data'nın her seferinde sıfırlanmasi icindir eger bu kritik satir olmasaydi ekranda sürekli kareler ve yuvarlaklar olurdu ve asla silinmezdi.

            for results in model_results:       
                for result in results:
                    coordinates = result.boxes.xywh[0]      #uzunluk genislik x ve y ekseni cinsinden koordinatlari alır (x ve y tam merkez olmak üzere)
                    x,y,w,h = map(int,coordinates)      #tamsayı donusumu tüm koordinat ve uzunluk genislik verisi üzerinde yapılıp unpack edilir mağ ile her degiskene coordinates iterable'ı üzerinde int built-in'i uygulanir.

                    px1,py1 = x - w // 2, y - h // 2    # x ekseninde uzunluk ve genislik kadar yer acilir baslangic bitis belirlenirm her ikisinin yarisi bir bütün olusturur
                    px2,py2 = x + w // 2, y + h // 2    #y ekseninde uzunluk ve genislik kadar yer acilir baslangic bitis belirlenir her ikisinin yarisi bir bütün olusturur

                    output_data.append((px1,px2,py1,py2))       #en sonunda x baslangic x bitis y baslangic y bitis degerleri tuple icinde output data vektörüne append edilir


if os.path.exists(model_directory):     #eger model konumunda model zaten varsa sadece modeli yükleriz
    model = YOLO(model_directory)       #model yüklenir

else:                                   #eger yoksa
    os.makedirs(abs_path,exist_ok=True)     #hedef dizinde hedef isimli yeni bir klasor olsuturulur

    pretrained_model = YOLO('yolov8n.pt')   #onceden egitilmis bir yolo modeli yuklenir

    pretrained_model.train(data=DATA_PATH,      #model dataset ve egitim ayarlari uzerinden egitilir
                epochs=EPOCH,
                batch=BATCH_SIZE,
                imgsz=IMG_SIZE)

    pretrained_model.save(model_directory)      #model olusuturlan yeni klasore kaydedilir

    model = YOLO(model_directory)               #model yeni dizin üzerinden tekrar yuklenir 

def tracker_function():
    global model,morph_kernel,pan,tilt,P,last_masked_image          

    if model:
        capture = cv.VideoCapture(0)        #video yakalayici baslatilir

        while capture.isOpened() and event.is_set() != True:        
            ret,frame = capture.read()

            if not ret:
                print('Akistan goruntu cekilemedi')
                continue

            W,H = frame.shape[:2][::-1]
            W_o,H_o = W // 2, H // 2        #kameranın uzunluk genislik merkezleri hesaplanir

            hsv_matlike = cv.cvtColor(frame,cv.COLOR_BGR2HSV)       #goruntu uzerinde bgr -> hsv donusumu yapilir 

            mask_1 = cv.inRange(hsv_matlike,lower_range_1,upper_range_1)    #alt ve üst degerler araliginda renk maskeleri olusturulur
            mask_2 = cv.inRange(hsv_matlike,lower_range_2,upper_range_2)    
            mask = mask_1 + mask_2                                          #vektörel toplama ile iki maske birlestirilir ve tek bir maske elde edilir bu her aralıktan kırmızı tonun daha rahat tespit maskelenmesini saglar

            mask = cv.morphologyEx(mask,cv.MORPH_OPEN,kernel=morph_kernel)      #morfolojik acma kapama uygulanir
            mask = cv.morphologyEx(mask,cv.MORPH_CLOSE,kernel=morph_kernel)

            last_masked_image = cv.bitwise_and(frame,frame,mask=mask)       #0 ve 1 pikselleri icin maske guncel framedeki matrise uygulair ve elimizde binary bir maskeli gorsel olusur

            for px1,px2,py1,py2 in output_data:         #agir isleri yapan model threadinde last_masked_image tanimlandigi anda dolan output data degiskeni for loop ile unpack edilir
                frame = cv.rectangle(img=frame,         #bulunan nesne dikdortgen icine alinir
                                    pt1=(px1,py1),
                                    pt2=(px2,py2),
                                    color=(0,255,0),
                                    thickness=1)

                x_o,y_o = (px1 + px2) // 2, (py1 + py2) // 2        #cembersel alani tespit etmek icin once x ve y eksenlerinin cevresini bulup orjin noktalarını buluruz bu sayede ikisi bize çembersel alanı verir.

                XO_error,YO_error = x_o - W_o, y_o - H_o            #X ve Y eksenleri icin merkeze olan hata hesaplanir

                if abs(XO_error) > MAX_PIXEL_ERROR:     #mutlak piksel hatasi maksimum piksel hatasini gectiyse pan degeri p oransal degerine gore hataya oranla carpılarak düzeltilmeye calisilir burada hata hem negatif hemde pozitif olabilecegi icin aslinda p oransal degerine gore burada sabir bir cikarma islemindense hatanin yonune gore aci degeri ile oynanir eksilme y ve x eksenlerinin isaretlernini ters olma sebebi ise x ekseninde piksel arttikca goruntunun sonuna giderken y ekseninde piksel arttıkca assagıya gidilir piksel düstükce yukarıya cıkılır ikisi eksensel olarak tam tersi olduıgu icin isaretler aritmetik olarak ters olmak zorundadir. 
                    pan -= XO_error * P

                if abs(YO_error) > MAX_PIXEL_ERROR:
                    tilt += YO_error * P

                pan,tilt = max(0,min(180,pan)),max(0,min(180,tilt))     #pan ve tilt degerleri 180 ve 0 derece arasina sabitlenir ne gecer ne az kalır

                print('pan servo degres: {}      ||      tilt servo degres: {}'.format(pan,tilt))       #sonuclar terminale yazilir

                frame = cv.circle(img=frame,                    #cembersel alana gore hedef nesnenin dikdortgeni icine cember cizilir
                                center=(x_o,y_o),
                                radius=16,
                                color=(255,0,255),
                                thickness=1)


            cv.imshow('frame',frame)
            cv.imshow('mask',mask)

            if is_pressed('esc'):       #escye basılırsa stop event tetiklenir ve while donguleri aninda durur daha sonrasında opencv pencereleri kapatilir.
                event.set()
                cv.destroyAllWindows()

            cv.waitKey(25)



    else:
        print('Model bulunamadi')


if __name__ == "__main__":
    worker_thread = threading.Thread(target=model_function,     #model threadi tanimlanir.
                                 args=(model,))
    worker_thread.start()       #thread baslatilir
    tracker_function()          #ana cizim ve P oransal hesaplama fonksiyonu baslatilir 
    worker_thread.join(timeout=2.0)  # Ana thread'i, worker_thread bitene kadar (en fazla 2.0 saniye) bekletir.

