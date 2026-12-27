# The plan

Hand tracker that enables to controll the slides/PC. It is gonna be in the category Project-V3. 

Project-V3: build your intelligent application / algorithm
(using the appropriate frameworks such as TensorFlow,
PyTorch, etc.) [2-3 stud]

We are gonna find a model that does hand/body tracking/gesture recognition. Than we are gonna abstract on it and make an app that will allow us to controll the slides/computer.

## Strategy

One model that can track both gesture and hand state, or two separate models (preferably one). We are gonna research more models and compare them in the paper that we need to write - which CV model is best for touchless computer controll.

We should design the app in a way so that we can change the model easily - try different models, and then discuss which is the best for this kind of usecase. Also we should do that in the analysis part as well. Research models for hand tracking and see which

## Tasks to do

- [ ] Plan application
    - [X] What is it actually gonna do? 
    - [X] Analyze the domain - what other companies do, how do they do it, how do we differ.
    - [ ] Set some requirements on the performance - **IMPORTANT!** - the model/gesture choice will depend on these requirements.
    - [X] Find a motivation for it. - viz. Analysis_Vojta.md
          
- [ ] Define matrics based on which we are gona select the model

- [ ] Find a model that recognises hand/body state/pose
    - [ ] Set a goal of what is good enough? idk... do some shit so that we have stuff to write in the paper and our choices make sense!!
    - [ ] Test which gestures it can recognise/try different models for a specific gesture.
    - [ ] Write a protocol of how it was tested and why the specific one was selected.

- [ ] Find a model for human body tracking
    - [ ] Set a goal of what is good enough? idk... do some shit so that we have stuff to write in the paper and our choices make sense!!
    - [ ] Test different models for human body tracking.
    - [ ] Write a protocol of how it was tested and why the specific one was selected.

- [ ] TODO... rest of the tasks







