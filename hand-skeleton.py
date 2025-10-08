import cv2
import mediapipe as mp

# Initialize camera and Mediapipe
cap = cv2.VideoCapture(0)
hands = mp.solutions.hands.Hands()
draws = mp.solutions.drawing_utils

while True:
    # Read frame from camera
    _, frame = cap.read()

    # Convert BGR image to RGB for Mediapipe processing
    frameRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process the image to detect hands
    hand_obj = hands.process(frameRGB)

    # Check if hands are detected
    if hand_obj.multi_hand_landmarks:
        for hand_landmarks in hand_obj.multi_hand_landmarks:
            # Draw landmarks and connections on the original BGR frame
            draws.draw_landmarks(frame, hand_landmarks,
                                 mp.solutions.hands.HAND_CONNECTIONS)

    # Display the frame
    cv2.imshow("Hand Skeleton", frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) == ord("q"):
        break

# Release the camera and close all windows
cap.release()
cv2.destroyAllWindows()