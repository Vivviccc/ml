import time
import numpy as np
import cv2
from tflite_runtime.interpreter import Interpreter
from gpiozero import Button, LED

# Configuration
# Make sure to update these paths if your files are in a different location on your Pi
MODEL_PATH = "/home/jhosil/lab10_deployment/model.tflite"
LABELS_PATH = "/home/jhosil/lab10_deployment/labels.txt"

# Preprocessing config from Lab 9 (MobileNetV2_m1_t3)
INPUT_SIZE = (64, 64)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DISPLAY_INTERVAL = 4 # seconds LEDs stay on

# GPIO Pin Configuration (BCM numbering)
# Update these to match how you wired your breadboard!
BUTTON_PIN = 17 
# List of 5 LED pins corresponding to your 5 classes: Noodles, Rice, bottled water, canned goods, combo
LED_PINS = [4, 5, 6, 12, 13] 

def load_labels(path):
    with open(path, 'r') as f:
        return [line.strip() for line in f.readlines()]

def preprocess_image_style(image, style):
    # 1. Center-crop to a square to prevent squishing and remove background clutter
    h, w = image.shape[:2]
    min_dim = min(h, w)
    start_h = (h - min_dim) // 2
    start_w = (w - min_dim) // 2
    image = image[start_h:start_h+min_dim, start_w:start_w+min_dim]
    
    # 2. Resize to 64x64 using high-quality downsampling (INTER_AREA)
    image = cv2.resize(image, INPUT_SIZE, interpolation=cv2.INTER_AREA)
    
    if style == "pytorch_rgb":
        # RGB + standard ImageNet [0, 1] normalization
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
        image = (image - MEAN) / STD
    elif style == "pytorch_bgr":
        # BGR + standard ImageNet [0, 1] normalization (PyTorch with BGR loader)
        image = image.astype(np.float32) / 255.0
        image = (image - MEAN) / STD
    elif style == "scale_0_1":
        # RGB + simple [0, 1] scaling (no mean/std subtraction)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
    elif style == "keras_[-1_1]":
        # RGB + Keras [-1, 1] scaling (image / 127.5 - 1.0)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 127.5 - 1.0
        
    # Expand dims to match (1, 64, 64, 3) NHWC layout expected by TFLite
    image = np.expand_dims(image, axis=0)
    return image

def main():
    print("Initializing...")
    try:
        labels = load_labels(LABELS_PATH)
    except FileNotFoundError:
        print(f"Could not find {LABELS_PATH}. Make sure the path is correct.")
        labels = [f"Class {i}" for i in range(5)]
    
    # Initialize Interpreter
    try:
        interpreter = Interpreter(model_path=MODEL_PATH)
        interpreter.allocate_tensors()
    except ValueError:
        print(f"Could not find {MODEL_PATH}. Make sure the file exists.")
        return
        
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print(f"Model Input Details - Shape: {input_details[0]['shape']} | Type: {input_details[0]['dtype']}")
    
    # Warm-up inference to eliminate cold-start delay
    dummy_input = np.zeros(input_details[0]['shape'], dtype=np.float32)
    interpreter.set_tensor(input_details[0]['index'], dummy_input)
    interpreter.invoke()
    print("Warm-up complete.")
    
    # Initialize GPIO components to None/empty for safe cleanup
    button = None
    leds = []
    
    try:
        button = Button(BUTTON_PIN, bounce_time=0.1)
        leds = [LED(pin) for pin in LED_PINS]
    except Exception as e:
        print(f"\n❌ GPIO Initialization Failed: {e}")
        print("This usually means the GPIO pins are already claimed by another running script.")
        print("Please run 'pkill -f inference_app.py' on the Pi to kill background sessions and try again!\n")
        raise e
    
    print("System ready. Press the button to capture and infer.")
    
    try:
        while True:
            # Wait for button press
            button.wait_for_press()
            print("\nButton pressed! Capturing...")
            
            # Open camera on demand to completely bypass buffer freeze
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                print("Error: Could not open USB webcam.")
                continue
                
            # Quick warm-up to let the camera sensor adjust brightness/focus
            for _ in range(15): 
                cap.read()
            ret, frame = cap.read()
            
            # Release camera immediately after capture
            cap.release()
            
            if not ret:
                print("Failed to capture image.")
                continue
            
            # Print average brightness to verify if the camera is blind
            brightness = np.mean(frame)
            print(f"Camera Capture - Average Brightness: {brightness:.2f} (0 is pitch black, 255 is pure white)")
            
            # Automatic glare detection
            glare_pixels = np.sum(frame > 240) / frame.size * 100
            if glare_pixels > 8.0:
                print(f"⚠️  WARNING: High Glare Detected! ({glare_pixels:.1f}% of pixels are extremely bright/white).")
                print("   This blinding glare can completely confuse the AI. Try angling the camera or object slightly away from direct overhead lights!")
            
            # Calculate the crop coordinates to save the exact square the AI sees
            h, w = frame.shape[:2]
            min_dim = min(h, w)
            start_h = (h - min_dim) // 2
            start_w = (w - min_dim) // 2
            cropped_frame = frame[start_h:start_h+min_dim, start_w:start_w+min_dim]
            
            # Save both the wide raw frame and the square crop the AI actually looks at!
            cv2.imwrite("/home/jhosil/lab10_deployment/debug_raw.jpg", frame)
            cv2.imwrite("/home/jhosil/lab10_deployment/debug_crop.jpg", cropped_frame)
            
            # Preprocess the image using the true training style (pytorch_rgb)
            input_tensor = preprocess_image_style(frame, "pytorch_rgb")
            interpreter.set_tensor(input_details[0]['index'], input_tensor)
            
            # Run inference and measure latency
            start_time = time.time()
            interpreter.invoke()
            latency = (time.time() - start_time) * 1000
            
            output_tensor = interpreter.get_tensor(output_details[0]['index'])[0]
            pred_idx = np.argmax(output_tensor)
            pred_label = labels[pred_idx]
            conf = output_tensor[pred_idx]
            
            print(f"\nPrediction: {pred_label:<15} (Class {pred_idx}) | Confidence: {conf:.4f} | Latency: {latency:.2f} ms")
            
            # Drive the LED corresponding to the correct prediction
            leds[pred_idx].on()
            time.sleep(DISPLAY_INTERVAL)
            leds[pred_idx].off()
            
            print("Ready for next capture.")
            
    except KeyboardInterrupt:
        print("\nExiting gracefully...")
    finally:
        # Robustly cleanup hardware resources to release pin claims
        print("Cleaning up GPIO resources...")
        for led in leds:
            try:
                led.off()
                led.close()
            except Exception:
                pass
        if button is not None:
            try:
                button.close()
            except Exception:
                pass
        print("Cleanup complete.")

if __name__ == "__main__":
    main()
