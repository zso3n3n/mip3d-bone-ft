targetScope = 'subscription'

@description('Name of the resource group that contains the AKS platform.')
@minLength(1)
param resourceGroupName string = 'zs-medical-ray-demo'

@description('Create the resource group when true. When false, the resource group must already exist.')
param createResourceGroup bool = true

@description('Azure region for every regional resource.')
@allowed([
  'southafricanorth'
])
param location string = 'southafricanorth'

@description('Short, lowercase token used in resource names.')
@minLength(3)
@maxLength(12)
param namePrefix string = 'mip3d'

@description('Optional Kubernetes version. Leave empty to select the default supported AKS version.')
@maxLength(20)
param kubernetesVersion string = ''

@description('Initial H100 GPU node count.')
@minValue(0)
param gpuNodeCount int = 0

@description('Minimum H100 GPU node count.')
@minValue(0)
param gpuMinNodeCount int = 0

@description('Maximum H100 GPU node count. Increase this parameter before the full two-node run.')
@minValue(1)
param gpuMaxNodeCount int = 4

@description('Create the H100 node pool. Disable temporarily when the SKU is unavailable for the subscription.')
param deployGpuNodePool bool = true

@description('Kubernetes namespace for the workload identity federated credential.')
@minLength(1)
@maxLength(63)
param workloadNamespace string = 'mip3d-bone-ft'

@description('Kubernetes service account for the workload identity federated credential.')
@minLength(1)
@maxLength(253)
param workloadServiceAccount string = 'mip3d-training'

@description('Tags applied to the resource group and supported child resources.')
param tags object = {
  workload: 'mip3d-bone-ft'
  environment: 'dev'
  managedBy: 'bicep'
}

resource targetResourceGroup 'Microsoft.Resources/resourceGroups@2024-11-01' = if (createResourceGroup) {
  name: resourceGroupName
  location: location
  tags: tags
}

module platform 'modules/platform.bicep' = {
  name: 'deploy-${namePrefix}-platform'
  scope: resourceGroup(resourceGroupName)
  dependsOn: [
    targetResourceGroup
  ]
  params: {
    location: location
    namePrefix: namePrefix
    kubernetesVersion: kubernetesVersion
    gpuNodeCount: gpuNodeCount
    gpuMinNodeCount: gpuMinNodeCount
    gpuMaxNodeCount: gpuMaxNodeCount
    deployGpuNodePool: deployGpuNodePool
    workloadNamespace: workloadNamespace
    workloadServiceAccount: workloadServiceAccount
    tags: tags
  }
}

output resourceGroupId string = subscriptionResourceId('Microsoft.Resources/resourceGroups', resourceGroupName)
output aksClusterName string = platform.outputs.aksClusterName
output acrLoginServer string = platform.outputs.acrLoginServer
output storageAccountName string = platform.outputs.storageAccountName
output storageContainers string[] = platform.outputs.storageContainers
output workloadIdentityClientId string = platform.outputs.workloadIdentityClientId
output workloadIdentityPrincipalId string = platform.outputs.workloadIdentityPrincipalId
