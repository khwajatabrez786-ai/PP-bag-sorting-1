@echo off
echo 🔺 TRIANGLE GENERATOR - 15 RUNS
echo ================================

set /a count=1
:loop
if %count% gtr 15 goto end

echo.
echo ====== RUN %count% of 15 ======
echo 📸 Generating triangles...
python generate_training_images.py

echo 📤 Copying to upload folder...
python -c "import os, cv2; src='generated_triangles'; dst='data/raw/uploaded'; [cv2.imwrite(os.path.join(dst, f.replace('.png','.jpg')), cv2.imread(os.path.join(src,f))) for f in os.listdir(src) if f.endswith('.png')]"

echo 📦 Uploading to dataset...
echo y | python upload_triangles_simple.py

set /a count=%count%+1
goto loop

:end
echo.
echo ✅ ALL DONE!
echo Now run: python ultimate_auto_triangle_detector.py
pause