# -*- coding: utf-8 -*-
"""
Created on Thu Nov 16 14:51:25 2023

@author: Shinya-XPS310
"""

  def open_camera(self, camera_serial_number):
      # type: (str) -> TLCamera
      """
      Opens the camera with given serial number and returns it as a TLCamera instance.

      :param str camera_serial_number: The serial number of the camera to open.
      :returns: :class:`TLCamera<thorlabs_tsi_sdk.tl_camera.TLCamera>`

      """
      try:
          serial_number_bytes = camera_serial_number.encode("utf-8") + b'\0'#カメラのシリアルナンバーを文字コードにしている
          c_camera_handle = c_void_p()  # void *
          error_code = self._sdk.tl_camera_open_camera(serial_number_bytes, c_camera_handle)
          if error_code != 0:
              raise TLCameraError(_create_c_failure_message(self._sdk, "tl_camera_open_camera", error_code))#_sdkはdllからとってきた変数
          # noinspection PyProtectedMember
          return TLCamera._create(self._sdk, c_camera_handle)
      except Exception as exception:
          _logger.error("Could not open camera '{serial_number}'; {exception}".format(
              serial_number=str(camera_serial_number),
              exception=str(exception)))
          raise exception
          
class TLCamera(object):
    

    __key = object()

    @classmethod
    def _create(cls, sdk, camera):#open_cameraの返り値としてつかわれている。sdk = _sdk, camera = c_camera_handle = c_void_p()
        # type: (Any, Any) -> TLCamera
        return TLCamera(cls.__key, sdk, camera)
          
          




class Parent:
    
    def __init__(self):
        self._name = 'Fuma'
        self._birth = 2001
        
    
    def __enter__(self):
        print("前処理")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        print("後処理")
        
    def evaluate_birth(self):#22行目に相当する処理
        if self._birth >= 2001:
            return Child._create(self._name, self._birth)
        
        
class Child:
    
    __key = object()
    
    @classmethod
    def _create(cls, name, birth):
        return Child(name, birth)
    
    def __init__(self, name, birth):
        self._name = name
        self._birth = birth
        
    def __enter__(self):
         print("前処理2")
         return self

    def __exit__(self, exc_type, exc_value, traceback):
         print("後処理2")
    
    def introduction(self):
        print(f'My name is {self._name}. I was born in {self._birth}')
        
"""
"""


with Parent() as parent:
    with parent.evaluate_birth() as child:
        child.introduction()
    
        
    
    
    
    
    

    
    

    
    
    
    
    
    
    
    
    
    