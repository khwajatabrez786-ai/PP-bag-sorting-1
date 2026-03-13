# generate_triangles_loop.ps1
Write-Host "🔺 TRIANGLE GENERATOR - 15 RUNS" -ForegroundColor Cyan
Write-Host "=" * 50

for ($run=1; $run -le 15; $run++) {
    Write-Host "`n🔵 RUN $run OF 15" -ForegroundColor Yellow
    Write-Host "-" * 30
    
    # Generate triangles
    Write-Host "📸 Generating triangles..." -ForegroundColor Green
    python generate_training_images.py
    
    # Copy to upload folder
    Write-Host "📤 Copying to upload folder..." -ForegroundColor Green
    python -c "import os, cv2; src='generated_triangles'; dst='data/raw/uploaded'; [cv2.imwrite(os.path.join(dst, f.replace('.png','.jpg')), cv2.imread(os.path.join(src,f))) for f in os.listdir(src) if f.endswith('.png')]"
    
    # Upload all as triangles
    Write-Host "📦 Uploading to dataset..." -ForegroundColor Green
    python upload_triangles_simple.py
    
    # Count current triangles
    $tri = (Get-ChildItem -Path "data/labeled/triangles" -Filter *.jpg -ErrorAction SilentlyContinue).Count
    Write-Host "🔺 Total triangles so far: $tri" -ForegroundColor Magenta
}

Write-Host "`n✅ ALL DONE!" -ForegroundColor Green
Write-Host "Now run: python ultimate_auto_triangle_detector.py" -ForegroundColor Yellow
Write-Host "Then type 't' to train" -ForegroundColor Yellow