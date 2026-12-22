/* Function Prototypes and definitions for the Halo Catalogs */
#ifndef _HALOFIELD_H
#define _HALOFIELD_H

#include "InputParameters.h"
#include "OutputStructs.h"
#include "indexing.h"

#ifdef __cplusplus
extern "C" {
#endif

int ComputeHaloCatalog(float redshift_desc, float redshift, InitialConditions *boxes,
                       random_huge random_seed, HaloCatalog *halos_desc, HaloCatalog *halos);

#ifdef __cplusplus
}
#endif

#endif
