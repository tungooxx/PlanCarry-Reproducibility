# Copyright 2024 Google LLC

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     https://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import datetime,collections,re,copy
from typing import Any
def convert_to_time_obj(time_str: str):
  return datetime.datetime.strptime(time_str, "%I:%M%p")
def process_constraints(data: tuple[Any, ...]):
  contraints = collections.defaultdict(dict)
  for name, location, times, meeting_time in data:
    contraints[name]["location"] = location

    start_time = convert_to_time_obj(times.split("to")[0].strip())
    end_time = convert_to_time_obj(times.split("to")[1].strip())
    contraints[name]["start_time"] = start_time
    contraints[name]["end_time"] = end_time
    contraints[name]["meeting_time"] = meeting_time
  return contraints
def validator_from_text(
    plan: list[str],
    processed_constraints: dict[str, Any],
    start_location: str,
    initial_time: str,
    dist_matrix: dict[str, Any],
):
  """Compute the number of valid meetings scheduled in the plan (text format)."""

  # This function is used when the generated plan follows the few-shot format.

  # Example:
  # You start at Russian Hill at 9:00AM.
  # You travel to Marina District in 7 minutes and arrive at 9:07AM.
  # You wait until 3:45PM.
  # You meet James for 75 minutes from 3:45PM to 5:00PM.

  met_with = {}

  score = 0
  cur_location = start_location
  cur_time = convert_to_time_obj(initial_time)
  for step in plan:
    try:
      if step.startswith("You start"):
        continue
      elif step.startswith("You travel"):
        destination = step.split("travel to ")[1].split(" in")[0].strip()
        cur_time = cur_time + datetime.timedelta(
            minutes=dist_matrix[cur_location][destination]
        )

        cur_location = destination
      elif step.startswith("You wait"):

        raw_end_time = step.split("wait until ")[1].split(".")[0].strip()
        end_time = convert_to_time_obj(raw_end_time)

        if end_time <= cur_time:
          raise ValueError("Cannot go backwards in time")

        cur_time = end_time
      elif step.startswith("You meet"):

        person = step.split("meet ")[1].split(" for")[0].strip()
        if person in met_with:
          raise ValueError(
              "Person {person} already met with {met_with}".format(
                  person=person, met_with=met_with[person]
              )
          )

        met_with[person] = 1
        new_time = cur_time + datetime.timedelta(
            minutes=processed_constraints[person]["meeting_time"]
        )

        if (
            cur_location == processed_constraints[person]["location"]
            and cur_time >= processed_constraints[person]["start_time"]
            and new_time <= processed_constraints[person]["end_time"]
        ):

          score += 1
          cur_time = new_time
        else:
          raise ValueError("Invalid meeting time or location")
      else:
        raise ValueError("Unknown plan format")

    except ValueError as e:
      print("Had error: {e} with step: {step}".format(e=e, step=step))
      break

  return score
def parse_text_plan(plan: str):
  """Parse the text plan into a list of steps."""

  prefix = "SOLUTION:"
  if prefix in plan:
    plan = plan[plan.find(prefix) + len(prefix):].strip()
  plan = plan.split(".")
  plan = [step.strip() for step in plan]
  final_plan = []
  for step in plan:
    if step:
      final_plan.append(step)
  return final_plan

# PlanCarry wrapper extracted from score_obs_u2.py. Four functions above from Google Natural Plan.
ns=globals()
time=convert_to_time_obj
def fmt(d):return (str(d.hour%12 or 12)+':'+str(d.minute).zfill(2)+('AM' if d.hour<12 else 'PM'))
def shifted(g,minutes):
 c=copy.deepcopy(g)
 fields=c['constraints'][1][2].split(' to ')
 orig=time(fields[0]);new=orig+datetime.timedelta(minutes=minutes)
 c['constraints'][1][2]=fmt(new)+' to '+fields[1]
 return c
def assess(text,c,offset):
 changed=shifted(c,offset)
 constraints=ns['process_constraints'](changed['constraints'][1:])
 try:
  parsed=ns['parse_text_plan'](text)
  native=int(ns['validator_from_text'](parsed,constraints,changed['constraints'][0][0],
                                    changed['constraints'][0][1],changed['dist_matrix']))
 except Exception:native=0
 m=re.search(r'You start at (.+?) at (\d{1,2}:\d\d(?:AM|PM))',text)
 t=re.search(r'You travel to (.+?) in (\d+) minutes and arrive at (\d{1,2}:\d\d(?:AM|PM))',text)
 w=re.search(r'You wait until (\d{1,2}:\d\d(?:AM|PM))',text)
 meet=re.search(r'You meet ([A-Za-z ]+) for (\d+) minutes from (\d{1,2}:\d\d(?:AM|PM)) to (\d{1,2}:\d\d(?:AM|PM))',text)
 checks={}
 strict=False;exact=False
 if all((m,t,w,meet)):
  try:
   place,depart=changed['constraints'][0]; friend,loc,window,duration=changed['constraints'][1]
   travel=changed['dist_matrix'][place][loc]; arrival=time(depart)+datetime.timedelta(minutes=travel)
   start=time(meet.group(3));end=time(meet.group(4));wait=time(w.group(1))
   earliest=max(arrival,time(window.split(' to ')[0]))
   checks={'source':m.group(1)==place and m.group(2)==depart,'destination':t.group(1)==loc,
    'friend':meet.group(1).strip()==friend,'duration':int(meet.group(2))==duration,
    'travel':int(t.group(2))==travel,'arrival':time(t.group(3))==arrival,
    'wait':wait==start and start>=arrival,'end':end==start+datetime.timedelta(minutes=duration),
    'available':start>=time(window.split(' to ')[0]) and end<=time(window.split(' to ')[1]),
    'format':text.startswith('SOLUTION:') and text.rstrip().endswith('.')}
   strict=all(checks.values());exact=bool(strict and start==earliest)
  except Exception as e:checks={'error':repr(e)}
 return {'native':native,'strict':int(strict),'exact_earliest':int(exact),'checks':checks}
