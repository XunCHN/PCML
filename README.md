# Egocentric Online Action Segmentation via Parametric Context Memory Learning
This is the repository for our paper "Egocentric Online Action Segmentation via Parametric Context Memory Learning"

More details will be released after peer review. 

# Visualization

![](readme_files/quesadilla.gif)
![](readme_files/pinwheels.gif)

![Making a Quesadilla](readme_files/quesadilla.png)
![Making a Pinwheels](readme_files/pinwheels.png)

# Repository Structure

* main.py: Script to train and evaluate the model.  
* model.py: Contains the implementation of the neural network models.  
* PCML.py: Contains the implementation of the Parametric Context Perception(PCP) layer.
* eval.py: Evaluation script.
* batch_gen.py: Script for generating batches of data for training and evaluation.
* data/: Directory containing datasets, including ground truth and feature files.
* models/: Contains trained models.

# Data

**GTEA**: download GTEA data from [link1](https://zenodo.org/records/3625992#.Xiv9jGhKhPY) or [link2](https://mega.nz/#!O6wXlSTS!wcEoDT4Ctq5HRq_hV-aWeVF1_JB3cacQBQqOLjCIbc8). Please refer to [ms-tcn](https://github.com/yabufarha/ms-tcn) or [CVPR2024-FACT](https://github.com/ZijiaLewisLu/CVPR2024-FACT).  
**EgoProceL**: download EgoProceL data from [G-Drive](https://drive.google.com/drive/folders/1qYPLb7Flcl0kZWXFghdEpvrrkTF2SBrH). Please refer to [CVPR2024-FACT](https://github.com/ZijiaLewisLu/CVPR2024-FACT)  
**EgoPER**: download EgoPER data from [G-Drive](https://drive.google.com/drive/folders/1xZKJTme1FITMHKB3W_jMutFZV6O3pPDV?usp=sharing). Please refer to [EgoPER](https://www.khoury.northeastern.edu/home/eelhami/egoper.htm) for the original data.

# Usage
## Preprocessing Please refer to [ProTAS](https://github.com/Yuhan-Shen/ProTAS)
To generate the target progress values:  
``` python 
python utils/write_progress_values.py 
```
To generate task graphs from video transcripts:  
```python 
python utils/write_graph.py 
```

## Test
To test the model, use the following command:  
```python 
python main.py --action predict --dataset <dataset_name> --split <split_number> --exp_id ESMN --causal --graph 
```


**Note**: Theoretically, to test the model in an online setting, you should use the --action predict_online argument, which makes predictions frame by frame. However, if the model is set to be causal, it will only make predictions based on frames up to the current frame. In this case, using --action predict will produce the same results while being more efficient.
