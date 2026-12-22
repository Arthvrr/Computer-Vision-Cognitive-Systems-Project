# The plan

Hand tracker that enables to controll the slides/PC. It is gonna be in the category Project-V3. 

Project-V3: build your intelligent application / algorithm
(using the appropriate frameworks such as TensorFlow,
PyTorch, etc.) [2-3 stud]

We are gonna find a model that does hand/body tracking/gesture recognition. Than we are gonna abstract on it and make an app that will allow us to controll the slides/computer.

## Strategy

We are gonna need to combine two different models. One that will detect certain state of the body (ex. thumb touching the index finger on hand), and a body tracker. The body tracker will tracker will track the position of the hand - move the cursor and the detector will fire the actions - tell the program when to actually start tracking the hands.

## Tasks to do

- [ ] Plan application
    - [ ] What is it actually gonna do?
    - [ ] Analyze the domain - what other companies do, how do they do it, how do we differ.
    - [ ] Set some requirements on the performance - **IMPORTANT!** - the model/gesture choice will depend on these requirements.
    - [ ] Find a motivation for it.
- [ ] Find a model that recognises hand/body state/pose
    - [ ] Set a goal of what is good enough? idk... do some shit so that we have stuff to write in the paper and our choices make sense!!
    - [ ] Test which gestures it can recognise/try different models for a specific gesture.
    - [ ] Write a protocol of how it was tested and why the specific one was selected.
- [ ] Find a model for human body tracking
    - [ ] Set a goal of what is good enough? idk... do some shit so that we have stuff to write in the paper and our choices make sense!!
    - [ ] Test different models for human body tracking.
    - [ ] Write a protocol of how it was tested and why the specific one was selected.
- [ ] TODO... rest of the tasks







