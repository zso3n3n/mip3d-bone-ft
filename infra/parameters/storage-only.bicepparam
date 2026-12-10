using '../storage-only.bicep'

param resourceGroupName = 'zs-medical-ray-demo'
param location = 'southafricanorth'
param namePrefix = 'mip3d'
param tags = {
  workload: 'mip3d-bone-ft'
  environment: 'dev'
  managedBy: 'bicep'
}
