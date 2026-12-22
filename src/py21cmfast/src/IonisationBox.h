#ifndef _IONBOX_H
#define _IONBOX_H

#include "InputParameters.h"
#include "OutputStructs.h"

#ifdef __cplusplus
extern "C" {
#endif

int ComputeIonizedBox(float redshift, float prev_redshift, PerturbedField *perturbed_field,
                      PerturbedField *previous_perturbed_field, IonizedBox *previous_ionize_box,
                      TsBox *spin_temp, EmissivityFields *emissivity_fields,
                      InitialConditions *ini_boxes, IonizedBox *box);

#ifdef __cplusplus
}
#endif

#endif
