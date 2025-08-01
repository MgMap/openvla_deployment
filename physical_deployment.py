import requests
import json_numpy
json_numpy.patch()
import numpy as np
import cv2
from xarm.wrapper import XArmAPI

class XArmVLAController:
    def __init__(self, xarm_ip="192.168.1.xxx", vla_server_url="http://SERVER_IP:8000"):
        # Initialize XArm7
        self.arm = XArmAPI(xarm_ip)
        self.arm.motion_enable(enable=True)
        self.arm.set_mode(0)  # Position mode
        self.arm.set_state(state=0)  # Sport state
        
        # VLA server URL
        self.vla_url = vla_server_url + "/act"
        
        # Camera setup (adjust for your camera)
        self.camera = cv2.VideoCapture(0)  # or your camera index
        
    def get_camera_image(self):
        """Capture image from camera"""
        ret, frame = self.camera.read()
        if ret:
            # Resize to expected input size (256x256)
            frame = cv2.resize(frame, (256, 256))
            # Convert BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return frame
        return None
    
    def predict_action(self, instruction):
        """Get action prediction from VLA server"""
        image = self.get_camera_image()
        if image is None:
            return None
            
        try:
            response = requests.post(
                self.vla_url,
                json={"image": image, "instruction": instruction}
            )
            return response.json()
        except Exception as e:
            print(f"Error predicting action: {e}")
            return None
    
    def execute_action(self, action):
        """Execute predicted action on XArm7"""
        if action is None:
            return False
            
        try:
            # Assuming action is [x, y, z, rx, ry, rz, gripper]
            # You may need to adjust this based on your action space
            if len(action) >= 6:
                x, y, z, rx, ry, rz = action[:6]
                
                # Convert to XArm coordinate system (adjust scaling as needed)
                # This is a basic example - you'll need to calibrate these values
                position = [x * 1000, y * 1000, z * 1000]  # Convert to mm
                orientation = [rx, ry, rz]  # Radians
                
                # Move arm
                ret = self.arm.set_position(
                    *position, *orientation, 
                    speed=50, mvacc=100, wait=True
                )
                
                # Handle gripper if action includes it
                if len(action) > 6:
                    gripper_action = action[6]
                    if gripper_action > 0.5:  # Open gripper
                        self.arm.set_gripper_position(800, wait=True)
                    else:  # Close gripper
                        self.arm.set_gripper_position(0, wait=True)
                
                return ret == 0
            return False
        except Exception as e:
            print(f"Error executing action: {e}")
            return False
    
    def run_command(self, instruction):
        """Main function to run a command"""
        print(f"Executing instruction: {instruction}")
        
        # Get action prediction
        action = self.predict_action(instruction)
        if action is None:
            print("Failed to get action prediction")
            return False
        
        print(f"Predicted action: {action}")
        
        # Execute action
        success = self.execute_action(action)
        if success:
            print("Action executed successfully")
        else:
            print("Failed to execute action")
        
        return success
    
    def cleanup(self):
        """Clean up resources"""
        self.camera.release()
        self.arm.disconnect()

# Usage example
if __name__ == "__main__":
    # Replace with your XArm7 IP and VLA server IP
    controller = XArmVLAController(
        xarm_ip="192.168.1.xxx",
        vla_server_url="http://YOUR_SERVER_IP:8000"
    )
    
    try:
        # Example commands
        controller.run_command("pick up the red block")
        controller.run_command("move to the blue container")
        controller.run_command("place the object down")
        
    finally:
        controller.cleanup()