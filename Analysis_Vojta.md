# Analysis 

There are some softwares that do exactly what we want to do...
https://hand-tracker.com/

It looks like there are models that can do both hand tracking and state/gesture recognition. Or at least the hand-tracker does both...

https://neural-lab.com/blog/opencv-hand-tracking-vs-airtouch
say that that usage of ands instead of mouse is not ideal - it is good for a demo but not for e serious usage since people who didn't develop the thing are not used to the feel of the mouse and the controls. - it is not accessible on MacOS so that is our reason why we do it. 

use cases: https://neural-lab.com/

But their product seems to work and is usable so the implementation should be possible and not too hard.

?? How to set good metrics so that we can say that it works the way we want ?? 

How to set proper requirements so that we have a good way to determine if the project was succesfull? 

# What makes a good model for touchles hand tracking? @Arthur 🙏 - take a look at this, you might know better then me
- response time/computation time - try finding studies that say how much of a delay is reasonable
- accuracy ??
- ????

### Requirements

- It should be real time. The time between movement of the hand and movement of the mouse on the screen should be less than 0.5s

- It should work both when person sits in front of the computer and when he stays away from it in the sight of the camera

### OpenCV
https://github.com/eshansurendra/handTrackWithOpenCV/tree/main - some implementation of hand tracking using openCV
https://opencv.org/ - since there already exists an implementation using openCV it might be good library to use for the implementation

https://www.patentguru.com/US12638923B2 - patent that patents the computer controll implemented using image - it shouldn't stop us from anything

# Plan
We should design the app in a way so that we can change the model easily - try different models, and then discuss which is the best for this kind of usecase. Also we should do that in the analysis part as well. Research models for hand tracking and see which 
