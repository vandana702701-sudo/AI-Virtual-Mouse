import cv2
import mediapipe as mp 
import pyautogui
import numpy as np
import time

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

pyautogui.PAUSE = 0
pyautogui.MINIMUM_DURATION = 0

screen_width, screen_height = pyautogui.size()

mp_hands = mp.solutions.hands 
hands = mp_hands.Hands(
    static_image_mode=False,
    model_complexity=0,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
prev_x, prev_y = 0, 0
smoothing_factor = 5
click_cooldown = 0.35
last_click_time = 0
pinch_active = False
move_threshold = 3

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h,w,c =frame.shape
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb_frame.flags.writeable = False
    result=hands.process(rgb_frame)
    rgb_frame.flags.writeable = True
    
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # Drawing the full hand skeleton is expensive; draw only controls.
            
            index_tip = hand_landmarks.landmark[8]
            thumb_tip= hand_landmarks.landmark[4]
           
            index_x = int(index_tip.x*w)
            index_y = int(index_tip.y*h)
              
            thumb_x = int(thumb_tip.x*w)
            thumb_y = int(thumb_tip.y*h)
            
            screen_x = np.interp(index_x, [0,w], [0,screen_width])
            screen_y = np.interp(index_y, [0,h], [0,screen_height])
            
            current_x = prev_x + (screen_x - prev_x) / smoothing_factor
            current_y = prev_y + (screen_y - prev_y) / smoothing_factor
                                                  
            prev_x, prev_y = current_x, current_y

            if abs(current_x - screen_x) > move_threshold or abs(current_y - screen_y) > move_threshold:
                pyautogui.moveTo(current_x, current_y, duration=0)
            
            
            distance = np.hypot(index_x - thumb_x, index_y - thumb_y) 
            now = time.monotonic()
           
            if distance < 35 and not pinch_active and now - last_click_time > click_cooldown:
                pyautogui.click()
                last_click_time = now
                pinch_active = True
                cv2.putText(frame, "Click", (50,80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

            if distance >= 45:
                pinch_active = False

            cv2.circle(frame,(index_x,index_y),10,(255,0,255),cv2.FILLED)
            cv2.circle(frame,(thumb_x,thumb_y),8,(0,255,255),cv2.FILLED)
            cv2.line(frame,(index_x,index_y),(thumb_x,thumb_y),(255,255,255),2)
                        
    cv2.imshow("AI Virtual Mouse",frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): 
        break
cap.release()
cv2.destroyAllWindows()
