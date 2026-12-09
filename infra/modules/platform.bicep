targetScope = 'resourceGroup'

@description('Azure region for every regional resource.')
param location string

@description('Short token used in resource names.')
param namePrefix string

@description('Optional Kubernetes version.')
param kubernetesVersion string

@description('Initial H100 GPU node count.')
param gpuNodeCount int

@description('Minimum H100 GPU node count.')
param gpuMinNodeCount int

@description('Maximum H100 GPU node count.')
param gpuMaxNodeCount int

@description('Create the H100 node pool.')
param deployGpuNodePool bool

@description('Kubernetes namespace for the workload identity federated credential.')
param workloadNamespace string

@description('Kubernetes service account for the workload identity federated credential.')
param workloadServiceAccount string

@description('Tags applied to supported resources.')
param tags object

var uniqueSuffix = uniqueString(resourceGroup().id)
var safePrefix = toLower(namePrefix)
var vnetName = '${safePrefix}-${take(uniqueSuffix, 6)}-vnet'
var aksSubnetName = 'aks'
var privateEndpointSubnetName = 'private-endpoints'
var aksName = '${safePrefix}-${take(uniqueSuffix, 6)}-aks'
var prepPoolName = 'cpuprep'
var gpuPoolName = 'gpuh100'
var aksIdentityName = '${safePrefix}-${take(uniqueSuffix, 6)}-aks-id'
var workloadIdentityName = '${safePrefix}-${take(uniqueSuffix, 6)}-workload-id'
var acrName = take('${safePrefix}${uniqueSuffix}acr', 50)
var storageAccountName = take('${safePrefix}${uniqueSuffix}st', 24)
var logAnalyticsName = '${safePrefix}-${take(uniqueSuffix, 6)}-logs'
var storageContainerNames = [
  'raw'
  'prepared'
  'models'
  'checkpoints'
  'runs'
]
var workloadServiceAccounts = [
  'mip3d-preprocess'
  workloadServiceAccount
  'mip3d-mlflow'
]
var networkContributorRoleId = subscriptionResourceId('Microsoft.Authorization/roleDefinitions', '4d97b98b-1d4f-4787-a291-c67834d212e7')
var acrPullRoleId = subscriptionResourceId('Microsoft.Authorization/roleDefinitions', '7f951dda-4ed3-4680-a7ca-43fe172d538d')
var storageBlobDataContributorRoleId = subscriptionResourceId('Microsoft.Authorization/roleDefinitions', 'ba92f5b4-2d11-453d-a403-e96b0029c9fe')

resource aksIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2024-11-30' = {
  name: aksIdentityName
  location: location
  tags: tags
}

resource workloadIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2024-11-30' = {
  name: workloadIdentityName
  location: location
  tags: tags
}

resource virtualNetwork 'Microsoft.Network/virtualNetworks@2024-07-01' = {
  name: vnetName
  location: location
  tags: tags
  properties: {
    addressSpace: {
      addressPrefixes: [
        '10.40.0.0/16'
      ]
    }
    subnets: [
      {
        name: aksSubnetName
        properties: {
          addressPrefix: '10.40.0.0/20'
          privateEndpointNetworkPolicies: 'Disabled'
        }
      }
      {
        name: privateEndpointSubnetName
        properties: {
          addressPrefix: '10.40.16.0/24'
          privateEndpointNetworkPolicies: 'Disabled'
        }
      }
    ]
  }

  resource aksSubnet 'subnets' existing = {
    name: aksSubnetName
  }

  resource privateEndpointSubnet 'subnets' existing = {
    name: privateEndpointSubnetName
  }
}

resource aksSubnetRoleAssignment 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(virtualNetwork.id, aksIdentity.id, networkContributorRoleId)
  scope: virtualNetwork
  properties: {
    roleDefinitionId: networkContributorRoleId
    principalId: aksIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

resource logAnalytics 'Microsoft.OperationalInsights/workspaces@2025-02-01' = {
  name: logAnalyticsName
  location: location
  tags: tags
  properties: {
    sku: {
      name: 'PerGB2018'
    }
    retentionInDays: 30
    features: {
      enableLogAccessUsingOnlyResourcePermissions: true
    }
    publicNetworkAccessForIngestion: 'Enabled'
    publicNetworkAccessForQuery: 'Enabled'
  }
}

resource acr 'Microsoft.ContainerRegistry/registries@2025-04-01' = {
  name: acrName
  location: location
  tags: tags
  sku: {
    name: 'Premium'
  }
  properties: {
    adminUserEnabled: false
    anonymousPullEnabled: false
    publicNetworkAccess: 'Disabled'
    networkRuleBypassOptions: 'None'
    policies: {
      azureADAuthenticationAsArmPolicy: {
        status: 'enabled'
      }
      exportPolicy: {
        status: 'enabled'
      }
      retentionPolicy: {
        days: 7
        status: 'enabled'
      }
      trustPolicy: {
        status: 'disabled'
        type: 'Notary'
      }
    }
  }
}

resource storage 'Microsoft.Storage/storageAccounts@2025-01-01' = {
  name: storageAccountName
  location: location
  tags: tags
  kind: 'StorageV2'
  sku: {
    name: 'Standard_LRS'
  }
  properties: {
    accessTier: 'Hot'
    allowBlobPublicAccess: false
    allowSharedKeyAccess: false
    defaultToOAuthAuthentication: true
    minimumTlsVersion: 'TLS1_2'
    publicNetworkAccess: 'Disabled'
    supportsHttpsTrafficOnly: true
    isHnsEnabled: false
    networkAcls: {
      bypass: 'None'
      defaultAction: 'Deny'
    }
  }
}

resource blobService 'Microsoft.Storage/storageAccounts/blobServices@2025-01-01' = {
  parent: storage
  name: 'default'
  properties: {
    deleteRetentionPolicy: {
      allowPermanentDelete: false
      days: 30
      enabled: true
    }
    containerDeleteRetentionPolicy: {
      allowPermanentDelete: false
      days: 30
      enabled: true
    }
  }
}

resource storageContainers 'Microsoft.Storage/storageAccounts/blobServices/containers@2025-01-01' = [
  for containerName in storageContainerNames: {
    parent: blobService
    name: containerName
    properties: {
      publicAccess: 'None'
    }
  }
]

resource acrDnsZone 'Microsoft.Network/privateDnsZones@2020-06-01' = {
  name: 'privatelink.azurecr.io'
  location: 'global'
  tags: tags
}

resource blobDnsZone 'Microsoft.Network/privateDnsZones@2020-06-01' = {
  name: 'privatelink.blob.${environment().suffixes.storage}'
  location: 'global'
  tags: tags
}

resource acrDnsVnetLink 'Microsoft.Network/privateDnsZones/virtualNetworkLinks@2020-06-01' = {
  parent: acrDnsZone
  name: '${vnetName}-acr-link'
  location: 'global'
  properties: {
    registrationEnabled: false
    virtualNetwork: {
      id: virtualNetwork.id
    }
  }
}

resource blobDnsVnetLink 'Microsoft.Network/privateDnsZones/virtualNetworkLinks@2020-06-01' = {
  parent: blobDnsZone
  name: '${vnetName}-blob-link'
  location: 'global'
  properties: {
    registrationEnabled: false
    virtualNetwork: {
      id: virtualNetwork.id
    }
  }
}

resource acrPrivateEndpoint 'Microsoft.Network/privateEndpoints@2024-07-01' = {
  name: '${acrName}-pe'
  location: location
  tags: tags
  properties: {
    subnet: {
      id: virtualNetwork::privateEndpointSubnet.id
    }
    privateLinkServiceConnections: [
      {
        name: '${acrName}-connection'
        properties: {
          privateLinkServiceId: acr.id
          groupIds: [
            'registry'
          ]
        }
      }
    ]
  }
}

resource storagePrivateEndpoint 'Microsoft.Network/privateEndpoints@2024-07-01' = {
  name: '${storageAccountName}-blob-pe'
  location: location
  tags: tags
  properties: {
    subnet: {
      id: virtualNetwork::privateEndpointSubnet.id
    }
    privateLinkServiceConnections: [
      {
        name: '${storageAccountName}-blob-connection'
        properties: {
          privateLinkServiceId: storage.id
          groupIds: [
            'blob'
          ]
        }
      }
    ]
  }
}

resource acrPrivateDnsZoneGroup 'Microsoft.Network/privateEndpoints/privateDnsZoneGroups@2024-07-01' = {
  parent: acrPrivateEndpoint
  name: 'default'
  properties: {
    privateDnsZoneConfigs: [
      {
        name: 'registry'
        properties: {
          privateDnsZoneId: acrDnsZone.id
        }
      }
    ]
  }
}

resource blobPrivateDnsZoneGroup 'Microsoft.Network/privateEndpoints/privateDnsZoneGroups@2024-07-01' = {
  parent: storagePrivateEndpoint
  name: 'default'
  properties: {
    privateDnsZoneConfigs: [
      {
        name: 'blob'
        properties: {
          privateDnsZoneId: blobDnsZone.id
        }
      }
    ]
  }
}

resource aks 'Microsoft.ContainerService/managedClusters@2025-05-01' = {
  name: aksName
  location: location
  tags: tags
  dependsOn: [
    aksSubnetRoleAssignment
  ]
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: {
      '${aksIdentity.id}': {}
    }
  }
  sku: {
    name: 'Base'
    tier: 'Standard'
  }
  properties: {
    ...(empty(kubernetesVersion) ? {} : {
      kubernetesVersion: kubernetesVersion
    })
    dnsPrefix: '${safePrefix}-${take(uniqueSuffix, 6)}'
    enableRBAC: true
    aadProfile: {
      managed: true
      enableAzureRBAC: true
    }
    apiServerAccessProfile: {
      enablePrivateCluster: true
      privateDNSZone: 'system'
    }
    autoUpgradeProfile: {
      upgradeChannel: 'patch'
    }
    agentPoolProfiles: [
      {
        name: 'system'
        mode: 'System'
        type: 'VirtualMachineScaleSets'
        vmSize: 'Standard_D4ds_v5'
        count: 1
        minCount: 1
        maxCount: 3
        enableAutoScaling: true
        maxPods: 110
        osType: 'Linux'
        osSKU: 'Ubuntu'
        vnetSubnetID: virtualNetwork::aksSubnet.id
        nodeLabels: {
          'workload.azure.com/pool': 'system'
        }
      }
    ]
    networkProfile: {
      networkPlugin: 'azure'
      networkPolicy: 'azure'
      loadBalancerSku: 'standard'
      outboundType: 'loadBalancer'
      serviceCidr: '10.41.0.0/20'
      dnsServiceIP: '10.41.0.10'
      podCidr: '10.244.0.0/16'
    }
    oidcIssuerProfile: {
      enabled: true
    }
    securityProfile: {
      workloadIdentity: {
        enabled: true
      }
    }
    addonProfiles: {
      omsagent: {
        enabled: true
        config: {
          logAnalyticsWorkspaceResourceID: logAnalytics.id
        }
      }
    }
    disableLocalAccounts: true
  }
}

resource cpuPrepPool 'Microsoft.ContainerService/managedClusters/agentPools@2025-05-01' = {
  parent: aks
  name: prepPoolName
  properties: {
    mode: 'User'
    type: 'VirtualMachineScaleSets'
    vmSize: 'Standard_D8ds_v5'
    count: 0
    minCount: 0
    maxCount: 2
    enableAutoScaling: true
    maxPods: 110
    osType: 'Linux'
    osSKU: 'Ubuntu'
    vnetSubnetID: virtualNetwork::aksSubnet.id
    nodeLabels: {
      'workload.azure.com/pool': 'cpu-prep'
      'mip3d.io/compute-class': 'cpu'
    }
    scaleDownMode: 'Delete'
  }
}

resource gpuPool 'Microsoft.ContainerService/managedClusters/agentPools@2026-09-01' = if (deployGpuNodePool) {
  parent: aks
  name: gpuPoolName
  properties: {
    mode: 'User'
    type: 'VirtualMachineScaleSets'
    vmSize: 'Standard_ND96isr_H100_v5'
    count: gpuNodeCount
    minCount: gpuMinNodeCount
    maxCount: gpuMaxNodeCount
    enableAutoScaling: true
    maxPods: 30
    osType: 'Linux'
    osSKU: 'Ubuntu'
    vnetSubnetID: virtualNetwork::aksSubnet.id
    // The 2025-05-01 service accepts this managed-GPU shape, but the local
    // Bicep type definition has not added GPUProfile.nvidia yet.
    gpuProfile: any({
      driver: 'Install'
      nvidia: {
        managementMode: 'Managed'
      }
    })
    nodeLabels: {
      'workload.azure.com/pool': 'gpu-h100'
      'mip3d.io/gpu-placement': 'h100-training'
    }
    nodeTaints: [
      'workload.azure.com/accelerator=h100:NoSchedule'
    ]
    scaleDownMode: 'Delete'
  }
}

@batchSize(1)
resource workloadFederatedCredentials 'Microsoft.ManagedIdentity/userAssignedIdentities/federatedIdentityCredentials@2024-11-30' = [
  for serviceAccountName in workloadServiceAccounts: {
    parent: workloadIdentity
    name: 'aks-${workloadNamespace}-${serviceAccountName}'
    properties: {
      audiences: [
        'api://AzureADTokenExchange'
      ]
      issuer: aks.properties.oidcIssuerProfile.issuerURL
      subject: 'system:serviceaccount:${workloadNamespace}:${serviceAccountName}'
    }
  }
]

resource acrPullRoleAssignment 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(acr.id, aks.id, acrPullRoleId)
  scope: acr
  properties: {
    roleDefinitionId: acrPullRoleId
    principalId: aks.properties.identityProfile.kubeletidentity.objectId
    principalType: 'ServicePrincipal'
  }
}

resource storageBlobRoleAssignment 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(storage.id, workloadIdentity.id, storageBlobDataContributorRoleId)
  scope: storage
  properties: {
    roleDefinitionId: storageBlobDataContributorRoleId
    principalId: workloadIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

output aksClusterName string = aks.name
output acrLoginServer string = acr.properties.loginServer
output storageAccountName string = storage.name
output storageContainers string[] = storageContainerNames
output workloadIdentityClientId string = workloadIdentity.properties.clientId
output workloadIdentityPrincipalId string = workloadIdentity.properties.principalId
