import os
from videopreproc import Preprocessor

def main():
    # Path to the input YUV files and output folder
    input_dir = r"./AVS-CTC"  # Folder containing input YUV files
    output_dir = "./AVS-CTC-preprocessed"  # Folder to store output YUV files
    
    # Create an instance of the Preprocessor
    preprocessor = Preprocessor(
        device="cuda",  # Use GPU for processing
        num_blocks=5,
        num_channels=16
    )

    # Process a single file
    input_file = os.path.join(input_dir, "Tango2_3840x2160_60.yuv")  # Select a file for testing
    output_file = os.path.join(output_dir, "Tango2_3840x2160_60.yuv")
    preprocessor.process_file(input_file, output_file, batch_size=1, seconds=2)  # Process the first 2 seconds of the video

    # Process all files in the input folder
    preprocessor.process_folder(input_dir, output_dir, batch_size=1) 

if __name__ == "__main__":
    main()