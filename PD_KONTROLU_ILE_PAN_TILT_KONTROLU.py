import cv2 as cv 

cascader = cv.data.haarcascades + 'haarcascade_frontalface_default.xml'
cascade_filter = cv.CascadeClassifier(cascader)     #yüz yakalama algoritması

pan,tilt = 90,90        #pan ve tilt açıları

capture = cv.VideoCapture(0)        #görüntü akışı sağlayacak sınıf

P = 0.0008      #oransal
MAX_PIXEL_ERROR = 25        #makismum hata esigi

while capture.isOpened():           #eger akis basladi ise sonsuza kadar tekrarlan
    ret,frame = capture.read()      #durum ve gercek zamanli goruntu matrisini al

    if not ret:
        print('akistan goruntu cekilemedi')
        continue        #durum negatifse (false) dongunun bu adımını atla

    width,height = frame.shape[:2][::-1]        #h,w,c cıkısını h,w olarak alır ve w,h olarak ters çevirir
    width,height = width // 2, height // 2      #yarısını alır ve merkezleri elde ederiz

    gray_matlike = cv.cvtColor(frame,cv.COLOR_BGR2GRAY)     #goruntu matrisi gri tonlamaya cevirilir

    faces = cascade_filter.detectMultiScale(gray_matlike,       #yuz tespiti gri tonlamaya cevirilmis matris üzerinde yapılır
                                            1.1,
                                            5)

    if len(faces) > 0:      #cıkıs matrisinde birden fazla eleman varsa calis (içindeki elemanlar birer vektördür ve içleinde [x,y,w,h] formatında koordinat - en boy verisi vardır)
        for (x,y,w,h) in faces:     #vektörü döngü ile ayıkla 
            current_x,current_y = x + w // 2, y + h // 2        #x ve y eksenlerinden tespit edilen yüzün en boy degerlerine gore git
            error_x,error_y = current_x - width, current_y - height     #mevcut konumun hedef merkez konuma farkını bul -> derivative(D)

            if abs(error_x) > MAX_PIXEL_ERROR:      #eğer x ekseninin mutlak hatasi maksimumum piksel hata sinirini asti ise kosul calisir (mutlak hata alma sebebimiz eksi ve artı degerlerde kosulun şaşırmasını saglamaktır.)  
                pan -= error_x * P  #pan açısını x eksenini hatasının P oranı kadar azalt -> P x hatasi negatifte olabilir pozitifte bu nedenle - işaretine aldanmayın hem ekleme hem cikarma yapılır ancak x ekseninin arttıkça ileri azaldıkça geri gitmesi yüzünden - işaeti kullanılır

            if abs(error_y) > MAX_PIXEL_ERROR:
                tilt += error_y * P     #tilt acisi y ekseninde oldugu için ve goruntu matrislerinde y ekseni arttıkça assagiya gidildiği için burada işaret + dır.

            pan,tilt = max(0,min(180,pan)),max(0,min(180,tilt))     #pan ve tilt acilari 0,180 arasına sinirlanir ve daha düşük veya fazla olması engellenir.

            frame = cv.circle(frame,(current_x,current_y),36,(0,255,0),2)       #sabit merkez çemberi çizilir
            frame = cv.rectangle(frame,(x,y),(x + w, y + h),(255,0,255),2)      #tespit edilen yüzün x ve y eksenlerinden yüzün genisliği ve yüksekliği kadar bir dikdörgen çizilir.

            print('pan: {}  ||  tilt: {}'.format(pan,tilt))     #pan ve tilt açilari terminal ekranına yazdırılır.


    cv.imshow('PD x-y CONTROL',frame)       #goruntu gercek zamanli gosterilir.
    cv.waitKey(25)  #.
