import cv2
import numpy as np
import mediapipe as mp
import pyautogui
import time
import math

class VirtualMouse:
    def __init__(self):
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Screen dimensions
        self.screen_width, self.screen_height = pyautogui.size()
        
        # Camera dimensions
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Error: Could not open camera.")
            exit()
            
        self.cap.set(3, 1280)  # Width
        self.cap.set(4, 720)   # Height
        
        # Mouse control parameters
        self.prev_x, self.prev_y = 0, 0
        self.curr_x, self.curr_y = 0, 0
        self.smoothing = 3
        self.frame_reduction = 100
        self.click_threshold = 40
        
        # States
        self.last_click_time = 0
        self.click_cooldown = 0.5  # seconds between clicks
        self.last_scroll_time = 0
        self.scroll_cooldown = 0.2  # seconds between scroll actions
        
        # Virtual cursor position
        self.cursor_x, self.cursor_y = 0, 0
        
        print("Virtual Mouse initialized. Press 'q' to quit.")
        print("Gestures:")
        print("1. Index finger - Move cursor")
        print("2. Index + Middle fingers - Click")
        print("3. Index + Middle + Ring fingers - Scroll")

    def find_hands(self, img, draw=True):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)
        
        if self.results.multi_hand_landmarks and draw:
            for hand_landmarks in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    img, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                )
        return img

    def find_position(self, img, hand_no=0, draw=True):
        landmarks_list = []
        if self.results.multi_hand_landmarks:
            hand = self.results.multi_hand_landmarks[hand_no]
            for id, landmark in enumerate(hand.landmark):
                h, w, c = img.shape
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                landmarks_list.append([id, cx, cy])
                if draw and id in [4, 8, 12, 16, 20]:  # Only draw fingertips
                    color = (0, 255, 0) if id == 8 else ((0, 0, 255) if id == 12 else ((255, 0, 0) if id == 16 else (255, 255, 0)))
                    cv2.circle(img, (cx, cy), 10, color, cv2.FILLED)
                    cv2.putText(img, str(id), (cx + 15, cy), 
                               cv2.FONT_HERSHEY_PLAIN, 1, color, 2)
        return landmarks_list

    def check_finger_extended(self, landmarks, tip_id, pip_id):
        """Check if a specific finger is extended"""
        if len(landmarks) <= max(tip_id, pip_id):
            return False
        return landmarks[tip_id][2] < landmarks[pip_id][2]

    def get_extended_fingers(self, landmarks):
        """Get which specific fingers are extended"""
        extended = {
            'index': False,
            'middle': False,
            'ring': False,
            'pinky': False,
            'thumb': False
        }
        
        if len(landmarks) < 21:
            return extended
        
        # Check each finger
        extended['index'] = self.check_finger_extended(landmarks, 8, 6)    # Index finger
        extended['middle'] = self.check_finger_extended(landmarks, 12, 10) # Middle finger
        extended['ring'] = self.check_finger_extended(landmarks, 16, 14)   # Ring finger
        extended['pinky'] = self.check_finger_extended(landmarks, 20, 18)  # Pinky finger
        
        # Thumb - different logic (compare x coordinates)
        if len(landmarks) > 4:
            extended['thumb'] = landmarks[4][1] > landmarks[3][1]
        
        return extended

    def draw_virtual_cursor(self, img, x, y):
        # Draw a custom mouse cursor
        cursor_size = 20
        # Outer circle
        cv2.circle(img, (x, y), cursor_size, (0, 255, 0), 2)
        # Inner circle
        cv2.circle(img, (x, y), 5, (0, 255, 0), cv2.FILLED)
        # Crosshair
        cv2.line(img, (x - cursor_size, y), (x + cursor_size, y), (0, 255, 0), 1)
        cv2.line(img, (x, y - cursor_size), (x, y + cursor_size), (0, 255, 0), 1)
        
        return img

    def run(self):
        while True:
            success, img = self.cap.read()
            if not success:
                print("Failed to capture image")
                break
                
            img = cv2.flip(img, 1)
            img = self.find_hands(img)
            landmarks = self.find_position(img, draw=True)
            
            # Draw working area rectangle
            cv2.rectangle(img, (self.frame_reduction, self.frame_reduction), 
                         (1280 - self.frame_reduction, 720 - self.frame_reduction),
                         (255, 0, 255), 2)
            
            if len(landmarks) != 0:
                # Get which fingers are extended
                extended_fingers = self.get_extended_fingers(landmarks)
                
                # Display which fingers are extended
                finger_status = []
                if extended_fingers['index']: finger_status.append("Index")
                if extended_fingers['middle']: finger_status.append("Middle")
                if extended_fingers['ring']: finger_status.append("Ring")
                if extended_fingers['pinky']: finger_status.append("Pinky")
                if extended_fingers['thumb']: finger_status.append("Thumb")
                
                cv2.putText(img, f"Fingers: {', '.join(finger_status)}", (10, 50), 
                           cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 255, 0), 2)
                
                # Get the tip of the index finger for cursor position
                x1, y1 = landmarks[8][1], landmarks[8][2]
                
                # Convert coordinates to screen size
                x3 = np.interp(x1, (self.frame_reduction, 1280 - self.frame_reduction), (0, self.screen_width))
                y3 = np.interp(y1, (self.frame_reduction, 720 - self.frame_reduction), (0, self.screen_height))
                
                # Smooth movements
                self.curr_x = self.prev_x + (x3 - self.prev_x) / self.smoothing
                self.curr_y = self.prev_y + (y3 - self.prev_y) / self.smoothing
                
                # Store cursor position for drawing
                self.cursor_x, self.cursor_y = x1, y1
                
                # Index finger only - Move cursor
                if (extended_fingers['index'] and 
                    not extended_fingers['middle'] and 
                    not extended_fingers['ring'] and 
                    not extended_fingers['pinky']):
                    
                    pyautogui.moveTo(self.screen_width - self.curr_x, self.curr_y)
                    cv2.putText(img, "Mode: Cursor Move", (10, 80), 
                               cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 0), 2)
                
                # Index + Middle fingers - Click (ignore other fingers)
                elif (extended_fingers['index'] and 
                      extended_fingers['middle'] and 
                      not extended_fingers['ring']):
                    
                    current_time = time.time()
                    if current_time - self.last_click_time > self.click_cooldown:
                        pyautogui.click()
                        self.last_click_time = current_time
                        # Visual feedback for click
                        cv2.circle(img, (x1, y1), 25, (0, 255, 0), cv2.FILLED)
                        cv2.putText(img, "CLICK!", (x1 + 30, y1), 
                                   cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)
                    cv2.putText(img, "Mode: Click", (10, 80), 
                               cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 255), 2)
                
                # Index + Middle + Ring fingers - Scroll (ignore pinky and thumb)
                elif (extended_fingers['index'] and 
                      extended_fingers['middle'] and 
                      extended_fingers['ring'] and 
                      not extended_fingers['pinky']):
                    
                    current_time = time.time()
                    if current_time - self.last_scroll_time > self.scroll_cooldown:
                        # Scroll based on vertical movement
                        scroll_sensitivity = 3
                        scroll_y = int((self.curr_y - self.prev_y) * scroll_sensitivity)
                        
                        if scroll_y != 0:
                            pyautogui.scroll(scroll_y)
                            self.last_scroll_time = current_time
                            # Visual feedback for scrolling
                            if scroll_y > 0:
                                cv2.putText(img, "SCROLL UP", (x1 + 30, y1), 
                                           cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)
                            else:
                                cv2.putText(img, "SCROLL DOWN", (x1 + 30, y1), 
                                           cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)
                    
                    cv2.putText(img, "Mode: Scroll", (10, 80), 
                               cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)
                
                # Other combinations - show message
                else:
                    cv2.putText(img, "Use correct finger combinations", (10, 80), 
                               cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 0, 255), 2)
                
                self.prev_x, self.prev_y = self.curr_x, self.curr_y
            
            # Draw virtual cursor on the camera feed
            if len(landmarks) != 0:
                img = self.draw_virtual_cursor(img, self.cursor_x, self.cursor_y)
            
            # Display instructions with background for better visibility
            instructions = [
                "Index finger only: Move cursor",
                "Index + Middle: Click",
                "Index + Middle + Ring: Scroll",
                "Press 'q' to quit"
            ]
            
            # Draw background for instructions
            cv2.rectangle(img, (5, 620), (500, 710), (0, 0, 0), -1)
            cv2.rectangle(img, (5, 620), (500, 710), (255, 255, 255), 2)
            
            for i, instruction in enumerate(instructions):
                cv2.putText(img, instruction, (10, 650 + i * 20), 
                           cv2.FONT_HERSHEY_PLAIN, 1.2, (255, 255, 255), 2)
            
            cv2.imshow("AI Virtual Mouse - Correct Finger Detection", img)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    mouse = VirtualMouse()
    mouse.run()