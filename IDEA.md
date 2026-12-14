Program
-------

Lazy CW


High level summary
------------------

GUI program that connects to a TCI SDR Application, allows you to select a CW signal from the waterfall, deodes it, and allow you to reply in CW by typing.


Requirements
------------

Python3
customtkinter toolkit
CW Decoder:  DeepCW, a C library with example code/model in the deepcw-engine directory
Interface with SDR program using TCI.  CAT controls, and audio.  Example code (from a seperate project) reference in references/tci_audio_router.  Can copy and use this code, but include it directory.
CW sent via audio modulation (so we can send 3k wide SSB, select the signal, and reply back without tuning the actual radio)
Option to also send the audio being sent to DeepCW, to the speakers so the user can hear the signal too


UI Features
-----------

Header:     Shows frequency, and allows tuning the radio directly
Waterfall:  From the TCI audio, show the waterfall (that flows top to bottom) with a suitable color scheme.  Waterfall is clickable to select a frequency to decode (this will draw lines on the screen showing the bandpass), and the frequency that CW audio will generated at
Decoded Text:  A textarea to show the decoded audio.  Should be a clear button.  Newly decoded text should start with a new line, a timestamp, and the frequency.  After 10s of no decoded text, consider the next decoded text to be new
Send Text:  A textbox that allows the user to send CW.  There should be a way to select WPM, send a message, and stop a message that's in the process for being sent.


Notes about DeepCW
------------------

When the user selects a frequency on the waterfall, the program needs to apply a bandpass around the frequency and then shift it to a suitable frequency for the DeepCW model.  It's probably a good application for the narrow model.

The bandpass width should be based on the model.  If narrow is to narrow for the user to accurately select, then the normal model is fine.  There is plenty of processing avaiable.
