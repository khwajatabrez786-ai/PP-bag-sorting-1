import cv2

print("Testing camera...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Could not open camera!")
    exit()

print("✅ Camera opened successfully")
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if ret:
        # Show the frame
        cv2.imshow('Camera Test', frame)
        
        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    else:
        print("❌ Could not read frame")
        break

cap.release()
cv2.destroyAllWindows()