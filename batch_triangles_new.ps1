# batch_triangles_new.ps1
Write-Host "🔺 BATCH TRIANGLE GENERATOR - 10 RUNS" -ForegroundColor Cyan
Write-Host "=" * 50

for ($run=1; $run -le 10; $run++) {
    Write-Host "`n🔵 RUN $run OF 10" -ForegroundColor Yellow
    
    # Generate 200 images (100 triangles + 100 non-triangles)
    Write-Host "📸 Generating batch $run..." -ForegroundColor Green
    python generate_triangles_new.py
    
    # Train after each batch to see progress
    Write-Host "🎯 Training model..." -ForegroundColor Green
    python train_triangles_simple.py
}

Write-Host "`n✅ ALL DONE! 1000+ triangles generated!" -ForegroundColor Green