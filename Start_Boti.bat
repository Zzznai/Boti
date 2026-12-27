@echo off
cd /d "%~dp0"
echo 1. Latest trained Boti
echo 2. 10B pretrained base
echo 3. Random untrained model
set /p choice="Choose model (1/2/3): "
if "%choice%"=="2" (python chat.py --model base10B.pt) else if "%choice%"=="3" (python chat.py --model random.pt) else (python chat.py)
pause
