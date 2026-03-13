# batch_triangles.ps1
Write-Host "🔺 BATCH TRIANGLE GENERATION - 15 RUNS" -ForegroundColor Cyan
Write-Host "=" * 50

for ($i=1; $i -le 15; $i++) {
    Write-Host "`n🔵 RUN $i OF 15" -ForegroundColor Yellow
    Write-Host "-" * 30
    
    # Generate triangles
    Write-Host "📸 Generating triangles..." -ForegroundColor Green
    python generate_training_images.py
    
    # Copy to upload folder
    Write-Host "📤 Copying to upload folder..." -ForegroundColor Green
    python -c "import os, cv2; src='generated_triangles'; dst='data/raw/uploaded'; [cv2.imwrite(os.path.join(dst, f.replace('.png','.jpg')), cv2.imread(os.path.join(src,f))) for f in os.listdir(src) if f.endswith('.png')]"
    
    # Upload in batch
    Write-Host "📦 Uploading in batch..." -ForegroundColor Green
    python upload_triangles_batch.py
    
    # Don't train yet, just 'n' when asked
}

Write-Host "`n✅ ALL DONE!" -ForegroundColor Green