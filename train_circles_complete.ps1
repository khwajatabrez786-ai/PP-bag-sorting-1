# train_circles_complete.ps1
Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "⭕ CIRCLE TRAINING - GENERATING 1000+ SAMPLES" -ForegroundColor Cyan
Write-Host "=" * 60 -ForegroundColor Cyan

# Generate circles 15 times (100 each = 1500 samples)
for ($i=1; $i -le 15; $i++) {
    Write-Host "`n" + "-" * 40 -ForegroundColor Yellow
    Write-Host "🔄 RUN $i OF 15" -ForegroundColor Yellow
    Write-Host "-" * 40 -ForegroundColor Yellow
    
    # Generate
    Write-Host "📸 Generating circles..." -ForegroundColor Green
    python generate_circle_training.py
    
    # Upload
    Write-Host "📤 Uploading to dataset..." -ForegroundColor Green
    "ug`n" | python ultimate_auto_circle_detector.py
    
    # Skip training for now
    "n`n" | python ultimate_auto_circle_detector.py
    
    # Show progress
    $circle_count = (Get-ChildItem -Path "circle_data/labeled/circles" -Filter *.jpg -ErrorAction SilentlyContinue).Count
    $non_circle_count = (Get-ChildItem -Path "circle_data/labeled/not_circles" -Filter *.jpg -ErrorAction SilentlyContinue).Count
    Write-Host "📊 Current: ⭕ $circle_count circles, ◯ $non_circle_count non-circles" -ForegroundColor Cyan
}

Write-Host "`n" + "=" * 60 -ForegroundColor Green
Write-Host "✅ GENERATION COMPLETE!" -ForegroundColor Green
Write-Host "=" * 60 -ForegroundColor Green

# Final count
$final_circles = (Get-ChildItem -Path "circle_data/labeled/circles" -Filter *.jpg).Count
$final_non = (Get-ChildItem -Path "circle_data/labeled/not_circles" -Filter *.jpg).Count
Write-Host "📊 FINAL DATASET:" -ForegroundColor Cyan
Write-Host "   ⭕ Circles: $final_circles" -ForegroundColor Green
Write-Host "   ◯ Non-circles: $final_non" -ForegroundColor Yellow
Write-Host "   📦 Total: $($final_circles + $final_non)" -ForegroundColor Magenta

Write-Host "`n🎯 Ready to train! Run: python ultimate_auto_circle_detector.py and type 'y'" -ForegroundColor Yellow