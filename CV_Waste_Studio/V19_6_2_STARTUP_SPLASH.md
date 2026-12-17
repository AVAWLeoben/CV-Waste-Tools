# CV Waste Studio v19.6.2: starting window and start-step times

* A small "Starting CV Waste Studio ..." window opens at once when you start
  Studio. It shows the current start step and the seconds since the click,
  and it closes when the Studio window is open. You can still open more than
  one Studio window, as before.
* If the start fails, the window shows the error for 8 seconds.
* `logs/startup_timing.log` lists the time of each start step, for example:

      2026-12-16 18:32:17  +  0.00 s  Checking the saved Conda environment
      2026-12-16 18:32:18  +  0.40 s  Starting Studio in the Conda environment
      2026-12-16 18:32:19  +  1.90 s  Loading Studio
      2026-12-16 18:32:20  +  3.28 s  Studio window is open

  The Environment & setup log also shows "Studio opened N s after the launch".
* The update check starts 4 seconds after the Studio window is open and runs
  in the background. A slow or missing network does not delay the start.
* Set CVWS_NO_SPLASH=1 to switch the starting window off.
