# Smart Road Hazard Detection System

This project detects road hazards such as potholes and cracks from images using classical computer vision techniques in Python.

## What the project does

Given a road image, the system:
- identifies damaged regions (potholes or cracks)
- marks them on the image
- calculates a simple severity level (Low / Medium / High)

The goal is to show how image processing can be used to analyze road conditions.

---

## How it works

The pipeline is:

1. Preprocessing  
   - Convert image to grayscale  
   - Reduce noise  
   - Enhance contrast  

2. Road Detection  
   - Extract road region using color filtering  

3. Hazard Detection  
   - Detect potholes as dark regions  
   - Detect cracks as thin elongated structures  

4. Post-processing  
   - Clean the detection using morphology  
   - Extract contours  

5. Scoring  
   - Based on size and number of detected regions  

---

# Smart Road Hazard Detection System

This project detects road hazards such as potholes and cracks from images using classical computer vision techniques in Python.

## What the project does

Given a road image, the system:
- identifies damaged regions (potholes or cracks)
- marks them on the image
- calculates a simple severity level (Low / Medium / High)

The goal is to show how image processing can be used to analyze road conditions.

---

## How it works

The pipeline is:

1. Preprocessing  
   - Convert image to grayscale  
   - Reduce noise  
   - Enhance contrast  

2. Road Detection  
   - Extract road region using color filtering  

3. Hazard Detection  
   - Detect potholes as dark regions  
   - Detect cracks as thin elongated structures  

4. Post-processing  
   - Clean the detection using morphology  
   - Extract contours  

5. Scoring  
   - Based on size and number of detected regions  

---

## Setup (How to set it up)

1. Clone the repository
git clone https://github.com/YOUR_USERNAME/smart-road-hazard-detection.git
cd smart-road-hazard-detection

2. Install dependencies

3. Add images
Put images inside:
data/raw/


## How to run

1. Run on one image:
python src/main.py --image data/raw/road1.jpg

2.Run on all images:
python src/batch_test.py

Generate summary:
python src/batch_test_csv.py


---

## Output

For each image, the system prints:

- number of hazards detected  
- largest hazard area (in pixels)  
- severity (Low / Medium / High)  

It also saves:
- final output image → `outputs/detected/`
- intermediate steps → `outputs/intermediate/`

---

## Limitations

- May detect rough road textures as hazards  
- Depends on lighting and image quality  
- Not as accurate as deep learning models  

---

## Conclusion

This project shows how classical image processing can be applied to detect road damage and analyze severity from images.

---

Author:  
Vidit Kumar Singh  
VIT Bhopal University

