# Disable and re-enable camera in Device Manager
$camera = Get-PnpDevice | Where-Object {$_.FriendlyName -like "*camera*" -or $_.FriendlyName -like "*webcam*"}
if ($camera) {
    Write-Host "Found camera: $($camera.FriendlyName)" -ForegroundColor Green
    Disable-PnpDevice -InstanceId $camera.InstanceId -Confirm:$false
    Start-Sleep -Seconds 3
    Enable-PnpDevice -InstanceId $camera.InstanceId -Confirm:$false
    Write-Host "✅ Camera hardware reset complete" -ForegroundColor Green
} else {
    Write-Host "⚠️ No camera found in Device Manager" -ForegroundColor Yellow
}

Write-Host "`n✅ Camera hardware reset complete. Try your app now!" -ForegroundColor Green