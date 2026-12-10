@echo off
rem Double-click this one instead of run.bat when the game is dropping frames:
rem it starts the same program with the light preset (a 320x240 camera and the
rem model on every third frame). Same gestures, same keys, less work.
call "%~dp0run.bat" --lite %*
