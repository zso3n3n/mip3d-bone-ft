using '../main.bicep'

param resourceGroupName = 'zs-medical-ray-demo'
param createResourceGroup = false
param location = 'southafricanorth'
param namePrefix = 'mip3d'
param kubernetesVersion = ''
param gpuNodeCount = 0
param gpuMinNodeCount = 0
param gpuMaxNodeCount = 4
param deployGpuNodePool = true
param workloadNamespace = 'mip3d-bone-ft'
param workloadServiceAccount = 'mip3d-training'
param tags = {
  workload: 'mip3d-bone-ft'
  environment: 'dev'
  managedBy: 'bicep'
}
