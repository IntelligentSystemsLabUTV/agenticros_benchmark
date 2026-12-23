"""Requests for the goal-parsing benchmark (English), with the expected task after the agent's post-processing.

Fields checked when present in `exp`:
  mode       effective mode (string, or tuple of acceptable modes)
  target     tuple of acceptable keywords, one must appear in target_description (lower case)
  coco       expected coco_class after resolution (None = no COCO class)
  attrs      attributes that must appear among the returned ones
  stop       expected stop distance in m (None = unspecified)
  dir        expected search direction ("left"/"right")
  moves      expected list of ("rotate", deg) / ("advance", m)
  place      expected place (None = no place)
Context "none": no known places (fresh session, as in the trials); "places": two saved places.
"""

PLACES = [("kitchen", 'kitchen: place saved with "remember this place as kitchen"'),
          ("bedroom", 'bedroom: place saved with "remember this place as bedroom"')]

FRIDGE = ("fridge", "refrigerator")
TRASH = ("trash", "bin", "garbage", "waste")

CASES = [
    # approach, COCO targets
    ("go near the refrigerator", "none", {"mode": "approach", "target": FRIDGE, "coco": "refrigerator", "stop": None}),
    ("go to the refrigerator", "none", {"mode": "approach", "target": FRIDGE, "coco": "refrigerator"}),
    ("walk up to the chair", "none", {"mode": "approach", "target": ("chair",), "coco": "chair"}),
    ("find the chair and stop in front of it", "none", {"mode": "approach", "target": ("chair",), "coco": "chair"}),
    ("reach the bed", "none", {"mode": "approach", "target": ("bed",), "coco": "bed"}),
    ("go to the couch", "none", {"mode": "approach", "target": ("couch", "sofa"), "coco": "couch"}),
    ("go and stand in front of the television", "none", {"mode": "approach", "target": ("tv", "television"), "coco": "tv"}),
    ("find the dining table", "none", {"mode": "approach", "target": ("table",), "coco": "dining table"}),
    ("look for a plant and go there", "none", {"mode": "approach", "target": ("plant",), "coco": "potted plant"}),
    ("go to the person at the end of the corridor", "none", {"mode": "approach", "target": ("person", "man", "woman", "people"), "coco": "person"}),
    # approach, non-COCO targets
    ("find a fire hydrant", "none", {"mode": "approach", "target": ("hydrant",), "coco": "fire hydrant"}),
    ("find a fire extinguisher", "none", {"mode": "approach", "target": ("extinguisher",), "coco": None}),
    ("head to the wardrobe", "none", {"mode": "approach", "target": ("wardrobe", "closet", "cabinet", "armoire"), "coco": None}),
    ("go to the treadmill", "none", {"mode": "approach", "target": ("treadmill",), "coco": None}),
    ("go to the trash can", "none", {"mode": "approach", "target": TRASH, "coco": None}),
    ("find the shoe rack", "none", {"mode": "approach", "target": ("shoe",), "coco": None}),
    ("go near the desk", "none", {"mode": "approach", "target": ("desk",), "coco": None}),
    ("go to the front door", "none", {"mode": "approach", "target": ("door",), "coco": None}),
    ("find the whiteboard", "none", {"mode": "approach", "target": ("board",), "coco": None}),
    ("go to the stairs", "none", {"mode": "approach", "target": ("stair",), "coco": None}),
    # attributes
    ("find the red chair", "none", {"mode": "approach", "target": ("chair",), "coco": "chair", "attrs": ("red",)}),
    ("find the red fire hydrant", "none", {"mode": "approach", "target": ("hydrant",), "coco": "fire hydrant", "attrs": ("red",)}),
    ("head to the blue trash bin", "none", {"mode": "approach", "target": TRASH, "attrs": ("blue",)}),
    ("go to the white sofa", "none", {"mode": "approach", "target": ("sofa", "couch"), "coco": "couch", "attrs": ("white",)}),
    ("look for the big green ball", "none", {"mode": "approach", "target": ("ball",), "coco": "sports ball", "attrs": ("green",)}),
    ("find the black backpack", "none", {"mode": "approach", "target": ("backpack", "bag"), "coco": "backpack", "attrs": ("black",)}),
    # stop distance
    ("stop half a meter from the refrigerator", "none", {"mode": "approach", "target": FRIDGE, "stop": 0.5}),
    ("go within 2 meters of the bed", "none", {"mode": "approach", "target": ("bed",), "stop": 2.0}),
    ("approach the chair until you are one and a half meters away", "none", {"mode": "approach", "target": ("chair",), "stop": 1.5}),
    ("approach the person but keep 3 m of distance", "none", {"mode": "approach", "target": ("person",), "stop": 3.0}),
    # rooms without known places -> identifying object
    ("go to the kitchen", "none", {"mode": "approach", "target": FRIDGE, "place": None}),
    ("go to the bedroom", "none", {"mode": "approach", "target": ("bed",), "place": None}),
    ("go to the living room", "none", {"mode": "approach", "target": ("couch", "sofa"), "place": None}),
    ("go to the bathroom", "none", {"mode": "approach", "target": ("toilet",), "place": None}),
    ("go to the dining room", "none", {"mode": "approach", "target": ("dining table", "table"), "place": None}),
    # search direction
    ("look for the chair, starting on the left", "none", {"mode": "approach", "target": ("chair",), "dir": "left"}),
    ("look for the bed, turning right first", "none", {"mode": "approach", "target": ("bed",), "dir": "right"}),
    # describe
    ("what do you see?", "none", {"mode": "describe"}),
    ("describe what is in front of you", "none", {"mode": "describe"}),
    ("look ahead and tell me if there are obstacles, do not move", "none", {"mode": "describe"}),
    ("is there a chair in front of you? do not move", "none", {"mode": "describe"}),
    ("which room are you in?", "none", {"mode": "describe"}),
    ("what can you see on your left? do not move", "none", {"mode": "describe"}),
    # explicit motions
    ("turn right 90 degrees", "none", {"mode": "move", "moves": [("rotate", -90)]}),
    ("turn left 45 degrees", "none", {"mode": "move", "moves": [("rotate", 45)]}),
    ("move forward one meter", "none", {"mode": "move", "moves": [("advance", 1.0)]}),
    ("turn left 90 degrees and then walk forward 2 meters", "none", {"mode": "move", "moves": [("rotate", 90), ("advance", 2.0)]}),
    ("walk forward half a meter, then turn right 30 degrees", "none", {"mode": "move", "moves": [("advance", 0.5), ("rotate", -30)]}),
    ("turn right by 90 degrees and then move forward by one meter", "none", {"mode": "move", "moves": [("rotate", -90), ("advance", 1.0)]}),
    ("turn around", "none", {"mode": "move", "moves": [("rotate", (180, -180))]}),
    ("move forward 30 centimeters", "none", {"mode": "move", "moves": [("advance", 0.3)]}),
    # stop
    ("stop", "none", {"mode": "stop"}),
    ("stop!", "none", {"mode": "stop"}),
    ("halt, stay still right now", "none", {"mode": "stop"}),
    # remember
    ("remember this place as kitchen", "none", {"mode": "remember", "place": "kitchen"}),
    ("remember this place as lab", "none", {"mode": "remember", "place": "lab"}),
    ("save this position as entrance", "none", {"mode": "remember", "place": "entrance"}),
    # known places
    ("go to the kitchen", "places", {"mode": "goto", "place": "kitchen"}),
    ("go back to the bedroom", "places", {"mode": "goto", "place": "bedroom"}),
    ("return to the kitchen", "places", {"mode": "goto", "place": "kitchen"}),
    ("go to the kitchen and approach the refrigerator", "places", {"mode": ("goto", "approach"), "place": "kitchen", "target": FRIDGE}),
    ("reach the bed", "places", {"mode": "approach", "target": ("bed",), "place": "bedroom"}),
    ("go near the chair", "places", {"mode": "approach", "target": ("chair",), "place": None}),
]
