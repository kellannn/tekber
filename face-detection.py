import cv2

# Load the XML file for face detection
cascade_path = "haarcascade_frontalface_default.xml"
clf = cv2.CascadeClassifier(cascade_path) # [cite: 93]

camera = cv2.VideoCapture(0) # [cite: 94]

while True: # [cite: 95]
    _, frame = camera.read() # The slide code is missing the variable for the success flag, I've added '_'
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) # Convert to grayscale [cite: 97]

    # Detect faces
    faces = clf.detectMultiScale(
        gray, 
        scaleFactor=1.1, 
        minNeighbors=5, 
        flags=cv2.CASCADE_SCALE_IMAGE, 
        minSize=(30, 30) # [cite: 98, 99]
    )

    # Draw a rectangle around the detected faces
    for (x, y, width, height) in faces: # [cite: 100]
        cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 0, 255), 2) # (0, 0, 255) is red [cite: 101]

    cv2.imshow("Camera", frame) # [cite: 102]

    if cv2.waitKey(1) == ord('q'): # [cite: 103]
        break

camera.release() # [cite: 105]
cv2.destroyAllWindows() # [cite: 106]